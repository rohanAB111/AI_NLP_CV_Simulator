-- =========================================================================
-- PGCP-AI NLP & Computer Vision Interactive Simulation Platform
-- Developed by Dr. Rohan Borgalli, AI Trainer and Consultant
-- Run this script once in your Supabase SQL Editor to initialize tables.
-- =========================================================================

CREATE TABLE IF NOT EXISTS public.pgcp_nlp_cv_users (
    username TEXT PRIMARY KEY,
    full_name TEXT NOT NULL,
    email TEXT DEFAULT '',
    role TEXT NOT NULL CHECK (role IN ('admin', 'faculty', 'student')),
    password_hash TEXT NOT NULL,
    batch TEXT DEFAULT 'PGCP-AI Aug 2026',
    created_at TIMESTAMPTZ DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS public.pgcp_nlp_cv_progress (
    id TEXT PRIMARY KEY,
    username TEXT NOT NULL REFERENCES public.pgcp_nlp_cv_users(username) ON DELETE CASCADE,
    module_id INTEGER NOT NULL CHECK (module_id BETWEEN 1 AND 11),
    learning_takeaway TEXT DEFAULT '',
    quiz_score INTEGER DEFAULT 0,
    quiz_total INTEGER DEFAULT 5,
    quiz_attempts INTEGER DEFAULT 0,
    quiz_passed BOOLEAN DEFAULT FALSE,
    last_answers_json TEXT DEFAULT '{}',
    updated_at TIMESTAMPTZ DEFAULT NOW(),
    UNIQUE(username, module_id)
);

CREATE INDEX IF NOT EXISTS idx_pgcp_progress_user ON public.pgcp_nlp_cv_progress(username);
CREATE INDEX IF NOT EXISTS idx_pgcp_progress_mod ON public.pgcp_nlp_cv_progress(module_id);

-- Disable RLS for direct PostgREST key access from Streamlit server.
-- If you enable RLS later, add explicit policies for SELECT/INSERT/UPDATE/DELETE.
ALTER TABLE public.pgcp_nlp_cv_users DISABLE ROW LEVEL SECURITY;
ALTER TABLE public.pgcp_nlp_cv_progress DISABLE ROW LEVEL SECURITY;
