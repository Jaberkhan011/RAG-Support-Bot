"""Persist corpus identity, catalog data, and stable chunk row indexes."""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB

revision = "0002_pgvector_corpus_rows"
down_revision = "0001_pgvector_schema"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("corpora", sa.Column("fingerprint", sa.String(128), nullable=True))
    op.add_column(
        "corpora",
        sa.Column("catalog_json", JSONB(), server_default=sa.text("'[]'::jsonb"), nullable=False),
    )
    op.add_column("chunks", sa.Column("corpus_id", sa.String(128), nullable=True))
    op.add_column("chunks", sa.Column("corpus_row", sa.Integer(), nullable=True))
    op.create_foreign_key(
        "fk_chunks_corpus_id_corpora",
        "chunks",
        "corpora",
        ["corpus_id"],
        ["id"],
        ondelete="CASCADE",
    )
    op.execute(
        """
        WITH ordered AS (
            SELECT chunks.id,
                   documents.corpus_id,
                   row_number() OVER (
                       PARTITION BY documents.corpus_id
                       ORDER BY chunks.document_id, chunks.ordinal, chunks.id
                   ) - 1 AS corpus_row
            FROM chunks
            JOIN documents ON documents.id = chunks.document_id
        )
        UPDATE chunks
        SET corpus_id = ordered.corpus_id,
            corpus_row = ordered.corpus_row
        FROM ordered
        WHERE chunks.id = ordered.id
        """
    )
    op.alter_column("chunks", "corpus_id", nullable=False)
    op.alter_column("chunks", "corpus_row", nullable=False)
    op.create_index("ix_chunks_corpus_id", "chunks", ["corpus_id"])
    op.create_unique_constraint("uq_chunks_corpus_row", "chunks", ["corpus_id", "corpus_row"])


def downgrade() -> None:
    op.drop_constraint("uq_chunks_corpus_row", "chunks", type_="unique")
    op.drop_index("ix_chunks_corpus_id", table_name="chunks")
    op.drop_constraint("fk_chunks_corpus_id_corpora", "chunks", type_="foreignkey")
    op.drop_column("chunks", "corpus_row")
    op.drop_column("chunks", "corpus_id")
    op.drop_column("corpora", "catalog_json")
    op.drop_column("corpora", "fingerprint")
