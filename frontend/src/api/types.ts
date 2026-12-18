export interface HealthResponse {
  status: string;
  app: string;
  gmaps_toolkit_loaded: boolean;
  public_demo_mode?: boolean;
  default_rag_mode?: "strict_retrieval" | "slm_synthesis";
  admin_auth_configured?: boolean;
  llm_provider: "ollama" | "openai";
  openai_configured: boolean;
  llm_controls?: {
    synthesis_enabled: boolean;
    openai_enabled: boolean;
    ollama_enabled: boolean;
  };
  rate_limit?: {
    enabled: boolean;
    window_seconds: number;
    heavy_per_min: number;
    llm_per_min: number;
  };
  llm: {
    configured_provider: string;
    active_provider: "ollama" | "openai";
    openai_configured: boolean;
    openai_model: string;
    openai_base_url: string;
    openai_timeout_s: number;
    ollama_default_model: string;
  };
  rag_index: {
    total_documents: number;
    policy_corpus_documents?: number;
    pdf_chunk_count?: number;
    pdf_indexed_files?: number;
    pdf_faiss_ntotal?: number;
    pdf_index_file?: string | null;
    pdf_index_size_bytes?: number;
    dense_backend: string;
    embedding_device: string;
    embedding_model: string;
    embedding_dim: number | null;
    faiss_ntotal: number;
    indexed_sources: string[];
    contains_google_text: boolean;
  };
  ollama: {
    reachable: boolean;
    base_url: string;
    available_models: string[];
    loaded_models: string[];
  };
  gpu: {
    name: string;
    vram_total_mib: number;
    vram_used_mib: number | null;
    vram_free_mib: number | null;
  };
}

export interface RagProviderInfo {
  id: "ollama" | "openai";
  label: string;
  available: boolean;
  default_model: string;
  requires_vram: boolean;
  cost_warning: boolean;
  disabled_reason: string | null;
}

export interface RagModelInfo {
  name: string;
  provider: "ollama" | "openai";
  available: boolean;
  parameter_size: string;
  approx_size: string;
  vram_note: string;
  cost_note: string;
  size_bytes: number | null;
  latest_benchmark: Record<string, unknown> | null;
}

export interface RagModelsResponse {
  public_demo_mode?: boolean;
  default_rag_mode?: "strict_retrieval" | "slm_synthesis";
  llm_synthesis_enabled?: boolean;
  openai_enabled?: boolean;
  ollama_enabled?: boolean;
  rate_limit_heavy_per_min?: number;
  rate_limit_llm_per_min?: number;
  active_provider: "ollama" | "openai";
  configured_provider: string;
  openai_configured: boolean;
  openai_default_model: string;
  openai_disabled_reason: string | null;
  ollama_reachable: boolean;
  ollama_default_model: string;
  gpu_busy: boolean;
  providers: RagProviderInfo[];
  models: RagModelInfo[];
}

export interface ComplianceAuditResponse {
  status: string;
  audited_at_utc: string;
  checks: Array<{ check: string; status: string; detail: string }>;
  violations: string[];
  place_id_refresh_tracker: {
    total_place_ids: number;
    valid_count: number;
    due_within_30_days: number;
    expired_count: number;
    earliest_refresh_due_utc: string | null;
  };
}

export interface KecamatanProfile {
  destination_id: string;
  destination_name: string;
  kecamatan: string;
  kecamatan_code: string;
  corridor_id: string;
  corridor_name: string;
  is_tngc_art31: boolean;
  is_landslide_art32: boolean;
  is_geothermal_ksk: boolean;
  latitude: number;
  longitude: number;
  marcos_score: number;
  marcos_rank: number;
  topsis_score: number;
  topsis_rank: number;
  mabac_score: number;
  mabac_rank: number;
  osm_polygon_pois: number;
  poi_count_1km: number;
  poi_count_2km: number;
  poi_count_3km: number;
  poi_density_3km: number;
  accommodation_3km: number;
  fnb_3km: number;
  transport_access_3km: number;
  health_safety_3km: number;
  tourism_cluster_3km: number;
  poi_shannon_diversity_3km: number;
  nearest_accommodation_km: number;
  nearest_fnb_km: number;
  nearest_health_km: number;
  google_tile_count: number;
  google_place_ids_csv: number;
  zone_google_poi_count: number;
  zone_google_mean_rating: number;
  zone_google_total_reviews: number;
  zone_google_mean_sentiment: number;
  primary_sentiment_score: number;
  primary_review_count: number;
  dominant_category: string;
  osm_vgi_anomaly_flag: string;
  google_aggregation_level: string;
  attribution: string;
}

export interface PolicyDoc {
  doc_id: string;
  destination_id: string;
  destination_name: string;
  kecamatan: string;
  source_type: string;
  document_ref: string;
  article_section: string;
  year: string;
  license: string;
  text: string;
  pdf_filename: string | null;
  secondary_pdfs: string[];
  pdf_url: string | null;
}

export type RagRoute = "analytic_mcdm" | "policy_rag" | "hybrid_analytic_policy" | "out_of_scope";
export type CitationStatus =
  | "CITATIONS_VALID"
  | "CITATIONS_PARTIAL"
  | "CITATIONS_MISSING"
  | "CITATIONS_HALLUCINATED"
  | "NOT_APPLICABLE";
export type RelevanceStatus = "RELEVANT" | "PARTIALLY_RELEVANT" | "LOW_RELEVANCE" | "INSUFFICIENT_EVIDENCE";

export interface RagHit {
  doc_id: string;
  destination_id: string;
  destination_name: string;
  source_type: string;
  source_origin?: "policy_corpus" | "pdf_chunk" | "analytic_datastore";
  filename?: string;
  retrieval_mode: string;
  rrf_score: number;
  bm25_score: number;
  dense_score: number;
  rerank_score: number | null;
  text: string;
  text_snippet: string;
  document_ref: string;
  title?: string;
  article_section: string;
  pasal_label?: string;
  page_start?: number | null;
  page_end?: number | null;
  page_label?: string | null;
  token_count?: number;
  year: string;
  license: string;
  pdf_filename: string | null;
  secondary_pdfs: string[];
  pdf_url: string | null;
}

export interface VectorIndexDocStatus {
  filename: string;
  doc_prefix: string;
  short_label: string;
  title: string;
  source_type: string;
  year: string;
  exists: boolean;
  size_bytes: number;
  pdf_url: string;
  status: "not_indexed" | "indexing" | "indexed" | "failed";
  file_sha256: string | null;
  current_sha256: string | null;
  hash_changed: boolean;
  page_count: number;
  text_page_count: number;
  empty_page_count: number;
  chunk_count: number;
  total_tokens: number;
  warning_message: string;
  error_message: string;
  last_indexed_at_utc: string | null;
  updated_at_utc: string | null;
}

export interface VectorIndexJobResult {
  filename: string;
  action: "indexed" | "skipped_unchanged" | "failed";
  status: string;
  file_sha256?: string;
  page_count: number;
  text_page_count: number;
  chunk_count: number;
  warning_message: string;
  error_message: string;
  elapsed_ms: number;
}

export interface VectorIndexJob {
  job_id: string;
  status: "pending" | "running" | "completed" | "completed_with_warnings" | "failed";
  force: boolean;
  target_files: string[];
  total_files: number;
  completed_files: number;
  current_file: string | null;
  stage: string;
  progress_pct: number;
  message: string;
  results: VectorIndexJobResult[];
  error_message: string | null;
  started_at_utc: string;
  finished_at_utc: string | null;
}

export interface VectorIndexStats {
  total_allowed_documents: number;
  indexed_documents_count: number;
  total_pages_indexed: number;
  total_text_pages_indexed: number;
  pdf_chunk_count: number;
  pdf_faiss_ntotal: number;
  policy_corpus_documents: number;
  total_vectors: number;
  embedding_model: string;
  embedding_dim: number | null;
  embedding_device: string;
  dense_backend: string;
  faiss_file_path: string;
  faiss_file_exists: boolean;
  faiss_file_size_bytes: number;
  contains_google_text: boolean;
}

export interface VectorIndexStatusResponse {
  documents: VectorIndexDocStatus[];
  stats: VectorIndexStats;
  busy: boolean;
  active_job: VectorIndexJob | null;
  latest_job: VectorIndexJob | null;
}

export interface VectorIndexSearchResponse {
  query: string;
  retrieval_mode: "hybrid" | "dense" | "bm25";
  filename_filter: string | null;
  include_policy_corpus: boolean;
  elapsed_ms: number;
  total_hits: number;
  hits: RagHit[];
}

export interface VerificationResult {
  verification_status: "VERIFIED" | "PARTIAL_WARNING" | "UNVERIFIED_FALLBACK";
  citation_status?: CitationStatus;
  relevance_status?: RelevanceStatus;
  route?: RagRoute;
  route_reason?: string;
  abstained?: boolean;
  cited_doc_ids: string[];
  raw_cited_doc_ids?: string[];
  citations_normalized_count?: number;
  normalized_answer?: string;
  valid_citations: string[];
  hallucinated_citations: string[];
  numeric_checks: {
    checked_count: number;
    matched_count: number;
    mismatches: string[];
  };
  fallback_summary: string | null;
}

export interface TelemetryResult {
  provider?: string;
  model: string | null;
  execution_label?: string;
  ttft_ms: number;
  gen_wall_ms: number;
  e2e_ms?: number;
  tokens_per_sec: number;
  prompt_eval_count: number;
  eval_count: number;
  prompt_tokens?: number;
  completion_tokens?: number;
  total_tokens?: number;
  peak_vram_mib: number | null;
  vram_skipped?: boolean;
  vram_mode?: "local_gpu" | "cloud_api_skipped" | "zero_llm_deterministic";
  vram_label?: string;
  fallback_reason?: string;
}

export interface McdmRankingsResponse {
  alpha: number;
  criteria: Array<{ name: string; direction: string }>;
  weights: {
    critic: Record<string, number>;
    merec: Record<string, number>;
    combined: Record<string, number>;
  };
  rankings: Array<{
    destination_id: string;
    destination_name: string;
    kecamatan: string;
    corridor_id: string;
    corridor_name: string;
    marcos_score: number;
    marcos_rank: number;
    topsis_score: number;
    topsis_rank: number;
    mabac_score: number;
    mabac_rank: number;
  }>;
  robustness: {
    inter_method_agreement?: Record<string, number>;
    weight_sensitivity_marcos?: Array<{
      criterion: string;
      delta_pct: number;
      spearman_vs_base: number;
      top1_preserved: boolean;
    }>;
    rank_reversal?: Record<
      string,
      {
        tested: boolean;
        method: string;
        removed_alternative: string;
        pairwise_reversals: number;
        top3_preserved: boolean;
        spearman_vs_full: number;
      }
    >;
  };
}

export interface BenchmarkRun {
  run_id: string;
  run_name: string;
  status: string;
  models: string[];
  retrieval_modes: string[];
  smoke_limit: number;
  total_items: number;
  completed_items: number;
  recommended_model: string | null;
  summary: {
    leaderboard?: Array<{
      provider?: "ollama" | "openai";
      model: string;
      retrieval_mode: string;
      n_queries: number;
      recall_at_3: number;
      mrr: number;
      citation_f1: number;
      exact_citation_f1?: number;
      raw_bracket_adherence?: number;
      raw_bracket_adherence_rate?: number;
      bracket_adherence: number;
      bracket_adherence_rate?: number;
      hallucinated_docid_rate: number;
      false_abstention_rate: number;
      mean_semantic_sim: number;
      mean_ttft_ms: number;
      mean_tok_s: number;
      mean_e2e_ms: number;
      total_prompt_tokens?: number;
      total_completion_tokens?: number;
      total_tokens?: number;
      max_peak_vram_mib: number | null;
      composite_score: number;
    }>;
  };
  error_message: string | null;
  started_at_utc: string;
  finished_at_utc: string | null;
}
