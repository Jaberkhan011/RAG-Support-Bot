"""Initial PostgreSQL corpus and pgvector schema."""

from alembic import op
import sqlalchemy as sa
from pgvector.sqlalchemy import Vector
from sqlalchemy.dialects.postgresql import JSONB

revision = "0001_pgvector_schema"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    op.create_table(
        "corpora",
        sa.Column("id", sa.String(128), primary_key=True),
        sa.Column("name", sa.String(255), nullable=False),
        sa.Column("embedding_model", sa.String(255), nullable=False),
        sa.Column("embedding_dimension", sa.Integer(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )
    op.create_table(
        "documents",
        sa.Column("id", sa.String(128), primary_key=True),
        sa.Column("corpus_id", sa.String(128), sa.ForeignKey("corpora.id", ondelete="CASCADE"), nullable=False),
        sa.Column("name", sa.String(512), nullable=False),
        sa.Column("source_path", sa.Text()),
        sa.Column("file_hash", sa.String(64)),
        sa.Column("metadata_json", JSONB(), nullable=False, server_default="{}"),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )
    op.create_index("ix_documents_corpus_id", "documents", ["corpus_id"])
    op.create_table(
        "chunks",
        sa.Column("id", sa.String(256), primary_key=True),
        sa.Column("document_id", sa.String(128), sa.ForeignKey("documents.id", ondelete="CASCADE"), nullable=False),
        sa.Column("page", sa.Integer()),
        sa.Column("ordinal", sa.Integer()),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("embedding", Vector(384), nullable=False),
        sa.Column("metadata_json", JSONB(), nullable=False, server_default="{}"),
    )
    op.create_index("ix_chunks_document_id", "chunks", ["document_id"])
    op.create_index("ix_chunks_embedding_hnsw", "chunks", ["embedding"], postgresql_using="hnsw", postgresql_ops={"embedding": "vector_cosine_ops"})
    op.create_table(
        "parent_passages",
        sa.Column("id", sa.String(256), primary_key=True),
        sa.Column("document_id", sa.String(128), sa.ForeignKey("documents.id", ondelete="CASCADE"), nullable=False),
        sa.Column("page", sa.Integer()),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("metadata_json", JSONB(), nullable=False, server_default="{}"),
    )
    op.create_index("ix_parent_passages_document_id", "parent_passages", ["document_id"])
    op.create_table(
        "retrieval_evaluation_runs",
        sa.Column("id", sa.String(128), primary_key=True),
        sa.Column("corpus_id", sa.String(128), sa.ForeignKey("corpora.id", ondelete="SET NULL")),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("parameters", JSONB(), nullable=False, server_default="{}"),
        sa.Column("metrics", JSONB(), nullable=False, server_default="{}"),
    )
    op.create_index("ix_retrieval_evaluation_runs_corpus_id", "retrieval_evaluation_runs", ["corpus_id"])


def downgrade() -> None:
    op.drop_index("ix_retrieval_evaluation_runs_corpus_id", table_name="retrieval_evaluation_runs")
    op.drop_table("retrieval_evaluation_runs")
    op.drop_index("ix_parent_passages_document_id", table_name="parent_passages")
    op.drop_table("parent_passages")
    op.drop_index("ix_chunks_embedding_hnsw", table_name="chunks")
    op.drop_index("ix_chunks_document_id", table_name="chunks")
    op.drop_table("chunks")
    op.drop_index("ix_documents_corpus_id", table_name="documents")
    op.drop_table("documents")
    op.drop_table("corpora")
