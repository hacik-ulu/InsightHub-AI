"""Persist cleaned sales records and initialize the PostgreSQL schema."""

from datetime import date
from decimal import Decimal

import pandas as pd
from sqlalchemy import CheckConstraint, Date, Numeric, Text, text
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from . import database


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


def initialize_database() -> None:
    """Verify connectivity and create tables that do not exist yet."""
    with database.get_engine().begin() as connection:
        connection.execute(text("SELECT 1"))
        Base.metadata.create_all(connection)


def save_sales(cleaned: pd.DataFrame) -> None:
    """Insert cleaned rows in one transaction, preserving existing orders."""
    if cleaned.empty:
        return

    table = Sale.__table__
    columns = [column.name for column in table.columns]
    records = cleaned.loc[:, columns].sort_values("order_id").to_dict("records")
    for record in records:
        record["order_date"] = record["order_date"].date()
        record["quantity"] = Decimal(int(record["quantity"]))
        record["unit_price"] = Decimal(str(record["unit_price"]))

    statement = insert(table).on_conflict_do_nothing(index_elements=[table.c.order_id])
    with database.session_scope() as session:
        session.execute(statement, records)


if __name__ == "__main__":
    try:
        initialize_database()
    except database.DatabaseConfigurationError as error:
        raise SystemExit(str(error)) from None
    except SQLAlchemyError:
        raise SystemExit(
            "PostgreSQL connection or schema initialization failed."
        ) from None
    print("PostgreSQL connection verified and sales table initialized.")
