"""Widen corpus fingerprint storage for combined corpus hashes."""

from alembic import op
import sqlalchemy as sa

revision = "0003_widen_corpus_fingerprint"
down_revision = "0002_pgvector_corpus_rows"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.alter_column(
        "corpora",
        "fingerprint",
        existing_type=sa.String(128),
        type_=sa.String(256),
        existing_nullable=True,
    )


def downgrade() -> None:
    op.alter_column(
        "corpora",
        "fingerprint",
        existing_type=sa.String(256),
        type_=sa.String(128),
        existing_nullable=True,
    )
