"""add densify to processing jobs

Revision ID: a3d1c57e9b24
Revises: 612faee273d4
Create Date: 2026-12-27 10:05:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'a3d1c57e9b24'
down_revision: Union[str, Sequence[str], None] = '612faee273d4'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.add_column('processing_jobs',
                  sa.Column('densify', sa.String(length=32), server_default='default', nullable=False))


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_column('processing_jobs', 'densify')
