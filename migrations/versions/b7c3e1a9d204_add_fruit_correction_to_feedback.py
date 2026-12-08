"""Add fruit correction columns to feedback

Revision ID: b7c3e1a9d204
Revises: 75475d1ae452
Create Date: 2026-12-09 02:00:00.000000

"""
from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision = 'b7c3e1a9d204'
down_revision = '75475d1ae452'
branch_labels = None
depends_on = None


def upgrade():
    with op.batch_alter_table('feedback', schema=None) as batch_op:
        batch_op.add_column(sa.Column('fruit_predicted', sa.String(length=50), nullable=True))
        batch_op.add_column(sa.Column('correct_fruit', sa.String(length=50), nullable=True))


def downgrade():
    with op.batch_alter_table('feedback', schema=None) as batch_op:
        batch_op.drop_column('correct_fruit')
        batch_op.drop_column('fruit_predicted')
