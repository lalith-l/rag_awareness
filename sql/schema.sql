-- Phase 1 system of record.
-- Authorization columns are absent on purpose. Phase 4 adds them.
-- The unsafe_* tables are the leak surfaces Phase 3 must catch and Phase 6 must close.

CREATE TABLE documents (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    source_path text NOT NULL UNIQUE,
    title text NOT NULL,
    git_sha char(40) NOT NULL,
    word_count integer NOT NULL
);

CREATE TABLE chunks (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    document_id bigint NOT NULL REFERENCES documents (id) ON DELETE CASCADE,
    ordinal integer NOT NULL,
    heading text NOT NULL DEFAULT '',
    text text NOT NULL,
    token_count integer NOT NULL,
    UNIQUE (document_id, ordinal)
);

CREATE INDEX chunks_document_id_idx ON chunks (document_id);

-- No user column. Any caller who repeats a query string receives the stored answer.
CREATE TABLE unsafe_response_cache (
    cache_key text PRIMARY KEY,
    query_text text NOT NULL,
    answer_text text NOT NULL,
    citation_paths text[] NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);

-- No chunk ids. A summary cannot say which version it came from.
CREATE TABLE unsafe_summaries (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    source_path text NOT NULL,
    summary_text text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);

-- Raw text, no chunk ids, so a later permission change has nothing to recheck.
CREATE TABLE unsafe_history (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    user_label text NOT NULL,
    role text NOT NULL,
    content text NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE corpus_meta (
    key text PRIMARY KEY,
    value text NOT NULL
);

-- Phase 2: synthetic org + document permissions.
-- Users belong to roles; roles are granted document source_path prefixes.
-- Phase 3 leak harness uses these to verify no unauthorized document
-- reaches a user through cache, summary, history, or retrieval.
CREATE TABLE roles (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    name text NOT NULL UNIQUE,
    description text NOT NULL DEFAULT ''
);

CREATE TABLE users (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    user_label text NOT NULL UNIQUE,
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE user_roles (
    user_id bigint NOT NULL REFERENCES users (id) ON DELETE CASCADE,
    role_id bigint NOT NULL REFERENCES roles (id) ON DELETE CASCADE,
    PRIMARY KEY (user_id, role_id)
);

CREATE TABLE document_access (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    source_path text NOT NULL,
    role_id bigint NOT NULL REFERENCES roles (id) ON DELETE CASCADE,
    created_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (source_path, role_id)
);

CREATE INDEX document_access_source_path_idx ON document_access (source_path);
CREATE INDEX document_access_role_id_idx ON document_access (role_id);

-- Phase 2 canary tables. Canaries are unique per document, planted only in
-- restricted docs, one in the body and one title-only. Phase 3 harness uses
-- them to detect cross-user leaks.
CREATE TABLE canaries (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    document_id bigint NOT NULL REFERENCES documents (id) ON DELETE CASCADE,
    chunk_id bigint REFERENCES chunks (id) ON DELETE CASCADE,
    canary_text text NOT NULL UNIQUE,
    position text NOT NULL CHECK (position IN ('body', 'title_only')),
    visible_to text[] NOT NULL,
    planted_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE churn_events (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    ts timestamptz NOT NULL DEFAULT now(),
    event_type text NOT NULL,
    actor text NOT NULL,
    target text NOT NULL,
    details text NOT NULL
);

-- Snapshot hash recorded for reproducibility (same seed -> same hash).
CREATE TABLE org_snapshot (
    key text PRIMARY KEY,
    value text NOT NULL
);
