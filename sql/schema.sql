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
