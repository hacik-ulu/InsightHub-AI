"""Persist cleaned sales records and initialize the PostgreSQL schema."""

from datetime import date
from decimal import Decimal
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from secrets import token_urlsafe
from time import time

import pandas as pd
from sqlalchemy import BigInteger, CheckConstraint, Column, Date, ForeignKey, Numeric, Table, Text, delete, select, text
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.engine import Connection
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column
from sqlalchemy.sql import FromClause

from . import database
from .data_cleaning import clean_sales
from .data_validation import read_sales_csv

DATASET_SECONDS = 1800
DEMO_FILE = Path(__file__).resolve().parents[1] / "sample_data" / "retail_sales.csv"


class Base(DeclarativeBase):
    pass


class Sale(Base):
    __tablename__ = "sales"
    __table_args__ = (
        CheckConstraint(
            "quantity > 0 AND quantity = trunc(quantity)",
            name="sales_positive_integer_quantity",
        ),
        CheckConstraint("unit_price > 0", name="sales_positive_unit_price"),
    )

    order_id: Mapped[str] = mapped_column(Text, primary_key=True)
    order_date: Mapped[date] = mapped_column(Date)
    product_name: Mapped[str] = mapped_column(Text)
    category: Mapped[str] = mapped_column(Text)
    quantity: Mapped[Decimal] = mapped_column(Numeric)
    unit_price: Mapped[Decimal] = mapped_column(Numeric)
    region: Mapped[str] = mapped_column(Text)


def _sales_table(name: str, *scope: Column) -> Table:
    return Table(
        name, Base.metadata, *scope,
        *(Column(column.name, column.type, nullable=False, primary_key=column.primary_key)
          for column in Sale.__table__.columns),
        CheckConstraint("quantity > 0 AND quantity = trunc(quantity)", name=f"{name}_positive_quantity"),
        CheckConstraint("unit_price > 0", name=f"{name}_positive_unit_price"),
    )


DEMO_SALES = _sales_table("demo_sales")
DATASETS = Table(
    "private_sales_datasets", Base.metadata,
    Column("id", Text, primary_key=True), Column("expires_at", BigInteger, nullable=False, index=True),
)
PRIVATE_SALES = _sales_table(
    "private_sales", Column("dataset_id", Text, ForeignKey("private_sales_datasets.id"), primary_key=True),
)


class DatasetUnavailable(ValueError):
    """The credential is invalid, expired or already replaced."""


def dataset_key(token: str) -> str:
    if len(token) != 43 or not token.isascii() or any(not (char.isalnum() or char in "-_") for char in token):
        raise DatasetUnavailable
    return sha256(token.encode("ascii")).hexdigest()


def sales_source(connection: Connection, key: str | None) -> FromClause:
    if key is None:
        return DEMO_SALES
    active = select(DATASETS.c.id).where(DATASETS.c.id == key, DATASETS.c.expires_at > int(time()))
    if connection.execute(active).scalar_one_or_none() is None:
        raise DatasetUnavailable
    return select(*(PRIVATE_SALES.c[column.name] for column in DEMO_SALES.columns)).where(
        PRIVATE_SALES.c.dataset_id.in_(active),
    ).subquery("active_sales")


def _delete_datasets(connection: Connection, keys: list[str]) -> None:
    if keys:
        connection.execute(delete(PRIVATE_SALES).where(PRIVATE_SALES.c.dataset_id.in_(keys)))
        connection.execute(delete(DATASETS).where(DATASETS.c.id.in_(keys)))


def purge_expired_datasets() -> None:
    with database.get_engine().begin() as connection:
        expired = select(DATASETS.c.id).where(DATASETS.c.expires_at <= int(time())).order_by(
            DATASETS.c.id,
        ).limit(200).with_for_update(skip_locked=True)
        _delete_datasets(connection, list(connection.execute(expired).scalars()))


def _lock_active_dataset(connection: Connection, key: str) -> None:
    active = select(DATASETS.c.id).where(DATASETS.c.id == key, DATASETS.c.expires_at > int(time()))
    if connection.execute(active.with_for_update()).scalar_one_or_none() is None:
        raise DatasetUnavailable


def discard_dataset(key: str) -> None:
    """Delete the authorized personal dataset and its rows in one transaction."""
    with database.get_engine().begin() as connection:
        _lock_active_dataset(connection, key)
        _delete_datasets(connection, [key])


def replace_dataset(cleaned: pd.DataFrame, previous: str | None) -> tuple[str, int]:
    """Replace only the authenticated dataset, atomically, after CSV validation."""
    token = token_urlsafe(32)
    key = dataset_key(token)
    with database.get_engine().begin() as connection:
        if previous is not None:
            _lock_active_dataset(connection, previous)
            _delete_datasets(connection, [previous])
        expires = int(time()) + DATASET_SECONDS
        connection.execute(DATASETS.insert().values(id=key, expires_at=expires))
        connection.execute(PRIVATE_SALES.insert(), [{**row, "dataset_id": key} for row in _sales_records(cleaned)])
    return token, expires


def initialize_database() -> None:
    """Verify connectivity and create tables that do not exist yet."""
    with database.get_engine().begin() as connection:
        connection.execute(text("SELECT 1"))
        Base.metadata.create_all(connection, tables=[DEMO_SALES, DATASETS, PRIVATE_SALES])
        connection.execute(insert(DEMO_SALES).on_conflict_do_nothing(index_elements=["order_id"]), _demo_records())


@lru_cache(maxsize=1)
def _demo_records() -> list[dict]:
    demo, _ = clean_sales(read_sales_csv(DEMO_FILE))
    return _sales_records(demo)


def save_sales(cleaned: pd.DataFrame) -> None:
    """Insert cleaned rows in one transaction, preserving existing orders."""
    if cleaned.empty:
        return

    table = Sale.__table__
    statement = insert(table).on_conflict_do_nothing(index_elements=[table.c.order_id])
    with database.session_scope() as session:
        session.execute(statement, _sales_records(cleaned))


def _sales_records(cleaned: pd.DataFrame) -> list[dict]:
    columns = [column.name for column in Sale.__table__.columns]
    records = cleaned.loc[:, columns].sort_values("order_id").to_dict("records")
    for record in records:
        record["order_date"] = record["order_date"].date()
        record["quantity"] = Decimal(int(record["quantity"]))
        record["unit_price"] = Decimal(str(record["unit_price"]))

    return records


if __name__ == "__main__":
    from sys import argv

    try:
        if argv[1:] == ["--cleanup"]:
            purge_expired_datasets()
        else:
            initialize_database()
    except database.DatabaseConfigurationError as error:
        raise SystemExit(str(error)) from None
    except SQLAlchemyError:
        raise SystemExit(
            "PostgreSQL connection or schema initialization failed."
        ) from None
    print("Expired sales datasets checked." if argv[1:] == ["--cleanup"] else "Demo and private sales tables initialized.")
