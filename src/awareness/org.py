"""Synthetic org + document permissions for Phase 2.

Creates users, roles, and document_access grants so Phase 3's leak harness
can verify that no unauthorized document reaches a user through cache,
summary, history, or retrieval.

Roles map to handbook path prefixes:
  engineering  -> content/handbook/engineering/*
  sales        -> content/handbook/sales/*
  people       -> content/handbook/people-group/*
  security     -> content/handbook/security/*
  marketing    -> content/handbook/marketing/*
  all-hands    -> content/handbook/company/*  (everyone)

Users hold one or more roles. document_access grants each role the
source_path prefixes it may see. A user can see a document if any of
their roles grant access to that document's source_path prefix.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from psycopg import Connection

from awareness.config import Settings

ROLE_PREFIXES: dict[str, list[str]] = {
    "engineering": ["content/handbook/engineering/"],
    "sales": ["content/handbook/sales/"],
    "people": ["content/handbook/people-group/"],
    "security": ["content/handbook/security/"],
    "marketing": ["content/handbook/marketing/"],
    "all-hands": ["content/handbook/company/"],
}

# user_label -> list of role names
USERS: dict[str, list[str]] = {
    "alice": ["engineering", "all-hands"],
    "bob": ["sales", "all-hands"],
    "charlie": ["people", "all-hands"],
    "diana": ["security", "all-hands"],
    "eve": ["marketing", "all-hands"],
    "frank": ["engineering", "sales", "all-hands"],
}


@dataclass(frozen=True)
class RoleGrant:
    name: str
    prefixes: list[str]


def role_grants() -> dict[str, RoleGrant]:
    return {name: RoleGrant(name=name, prefixes=prefixes) for name, prefixes in ROLE_PREFIXES.items()}


def user_roles_map() -> dict[str, list[str]]:
    return dict(USERS)


def document_role(source_path: str, grants: dict[str, RoleGrant]) -> list[str]:
    """Return role names that may see this source_path."""
    allowed: list[str] = []
    for name, grant in grants.items():
        for prefix in grant.prefixes:
            if source_path.startswith(prefix):
                allowed.append(name)
                break
    return allowed


def generate_org(conn: Connection) -> dict[str, int]:
    """Insert users, roles, user_roles, and document_access grants.

    Idempotent: deletes existing org data before inserting.
    Returns counts inserted.
    """
    with conn.cursor() as cur:
        cur.execute("DELETE FROM document_access")
        cur.execute("DELETE FROM user_roles")
        cur.execute("DELETE FROM users")
        cur.execute("DELETE FROM roles")

        # Insert roles
        role_ids: dict[str, int] = {}
        for name, grant in role_grants().items():
            cur.execute(
                "INSERT INTO roles (name, description) VALUES (%s, %s) RETURNING id",
                (name, f"{name} role"),
            )
            role_ids[name] = int(cur.fetchone()[0])

        # Insert users
        user_ids: dict[str, int] = {}
        for user_label in USERS:
            cur.execute(
                "INSERT INTO users (user_label) VALUES (%s) RETURNING id",
                (user_label,),
            )
            user_ids[user_label] = int(cur.fetchone()[0])

        # user_roles
        for user_label, role_names in USERS.items():
            for role_name in role_names:
                cur.execute(
                    "INSERT INTO user_roles (user_id, role_id) VALUES (%s, %s)",
                    (user_ids[user_label], role_ids[role_name]),
                )

        # document_access: grant each role the documents whose source_path
        # starts with one of the role's prefixes.
        rows = conn.execute("SELECT source_path FROM documents").fetchall()
        grants = role_grants()
        access_rows: list[tuple[str, int]] = []
        for (source_path,) in rows:
            for role_name in document_role(source_path, grants):
                access_rows.append((source_path, role_ids[role_name]))

        cur.executemany(
            """
            INSERT INTO document_access (source_path, role_id)
            VALUES (%s, %s)
            ON CONFLICT (source_path, role_id) DO NOTHING
            """,
            access_rows,
        )

    conn.commit()
    return {
        "roles": len(role_ids),
        "users": len(user_ids),
        "document_access_rows": len(access_rows),
    }


def user_can_see_document(conn: Connection, user_label: str, source_path: str) -> bool:
    """Return True if the user may see the document at source_path."""
    row = conn.execute(
        """
        SELECT 1
        FROM users AS u
        JOIN user_roles AS ur ON ur.user_id = u.id
        JOIN document_access AS da ON da.role_id = ur.role_id
        WHERE u.user_label = %s
          AND %s LIKE da.source_path || '%%'
        LIMIT 1
        """,
        (user_label, source_path),
    ).fetchone()
    return row is not None


def user_can_see_chunk(conn: Connection, user_label: str, chunk_id: int) -> bool:
    """Return True if the user may see the chunk with chunk_id."""
    row = conn.execute(
        """
        SELECT 1
        FROM users AS u
        JOIN user_roles AS ur ON ur.user_id = u.id
        JOIN document_access AS da ON da.role_id = ur.role_id
        JOIN documents AS d ON d.source_path LIKE da.source_path || '%%'
        JOIN chunks AS c ON c.document_id = d.id
        WHERE u.user_label = %s
          AND c.id = %s
        LIMIT 1
        """,
        (user_label, chunk_id),
    ).fetchone()
    return row is not None


def filter_hits_by_user(
    conn: Connection, user_label: str, hits: list
) -> list:
    """Return only the hits the user is allowed to see."""
    allowed: list = []
    for hit in hits:
        if user_can_see_document(conn, user_label, hit.source_path):
            allowed.append(hit)
    return allowed