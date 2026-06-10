"""add_cases_table

Revision ID: a1b2c3d4e5f6
Revises: c6348b9f06b7
Create Date: 2026-06-10 12:00:00.000000

"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "a1b2c3d4e5f6"
down_revision: Union[str, None] = "c6348b9f06b7"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

case_status_enum = postgresql.ENUM(
    "active", "archived", name="case_status", create_type=False
)


def upgrade() -> None:
    op.execute(
        """
        DO $$ BEGIN
            CREATE TYPE case_status AS ENUM ('active', 'archived');
        EXCEPTION
            WHEN duplicate_object THEN null;
        END $$;
        """
    )

    op.create_table(
        "cases",
        sa.Column("id", sa.UUID(), nullable=False),
        sa.Column("tenant_id", sa.String(length=255), nullable=False),
        sa.Column("name", sa.String(length=512), nullable=False),
        sa.Column("description", sa.Text(), nullable=True),
        sa.Column("case_type", sa.String(length=128), nullable=False),
        sa.Column(
            "status",
            case_status_enum,
            nullable=False,
            server_default=sa.text("'active'::case_status"),
        ),
        sa.Column("document_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(op.f("ix_cases_tenant_id"), "cases", ["tenant_id"], unique=False)

    op.add_column("documents", sa.Column("case_id", sa.UUID(), nullable=True))
    op.create_index(op.f("ix_documents_case_id"), "documents", ["case_id"], unique=False)

    conn = op.get_bind()
    legacy_case_id = conn.execute(
        sa.text(
            """
            INSERT INTO cases (id, tenant_id, name, description, case_type, status, document_count)
            VALUES (gen_random_uuid(), 'default', 'Legacy Documents', 'Migrated documents', 'General', 'active', 0)
            RETURNING id
            """
        )
    ).scalar()

    conn.execute(
        sa.text("UPDATE documents SET case_id = :case_id WHERE case_id IS NULL"),
        {"case_id": legacy_case_id},
    )
    conn.execute(
        sa.text(
            """
            UPDATE cases SET document_count = (
                SELECT COUNT(*) FROM documents WHERE documents.case_id = cases.id
            )
            WHERE id = :case_id
            """
        ),
        {"case_id": legacy_case_id},
    )

    op.alter_column("documents", "case_id", nullable=False)
    op.create_foreign_key(
        "fk_documents_case_id_cases",
        "documents",
        "cases",
        ["case_id"],
        ["id"],
        ondelete="CASCADE",
    )


def downgrade() -> None:
    op.drop_constraint("fk_documents_case_id_cases", "documents", type_="foreignkey")
    op.drop_index(op.f("ix_documents_case_id"), table_name="documents")
    op.drop_column("documents", "case_id")
    op.drop_index(op.f("ix_cases_tenant_id"), table_name="cases")
    op.drop_table("cases")
    op.execute("DROP TYPE IF EXISTS case_status")
