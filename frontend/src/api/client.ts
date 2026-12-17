const BASE = "/api/v1";

async function fetchJson<T>(path: string, init?: RequestInit): Promise<T> {
  const resp = await fetch(`${BASE}${path}`, {
    headers: { "Content-Type": "application/json", ...(init?.headers || {}) },
    ...init,
  });
  if (!resp.ok) {
    let msg = `HTTP ${resp.status}`;
    try {
      const body = await resp.json();
      msg = body?.error?.message || body?.detail || msg;
    } catch {
      // ignore json parse error
    }
    throw new Error(msg);
  }
  return resp.json() as Promise<T>;
}

export const api = {
  getHealth: () => fetchJson<import("./types").HealthResponse>("/health"),
  getComplianceAudit: () => fetchJson<import("./types").ComplianceAuditResponse>("/compliance/audit"),
  getKecamatanGeoJson: () => fetchJson<GeoJSON.FeatureCollection>("/gis/kecamatan"),
  getKecamatanDetail: (id: string) =>
    fetchJson<{
      profile: import("./types").KecamatanProfile;
      county_medians: Record<string, number>;
      corridor_medians: Record<string, number>;
      e3_policy_action: Record<string, string> | null;
      dss_brief: Record<string, unknown> | null;
      related_policy_docs: import("./types").PolicyDoc[];
    }>(`/gis/kecamatan/${encodeURIComponent(id)}`),
  getOsmPois: (params?: { kecamatan?: string; bucket?: string; limit?: number }) => {
    const sp = new URLSearchParams();
    if (params?.kecamatan) sp.set("kecamatan", params.kecamatan);
    if (params?.bucket) sp.set("bucket", params.bucket);
    if (params?.limit) sp.set("limit", String(params.limit));
    const q = sp.toString();
    return fetchJson<GeoJSON.FeatureCollection & { total_matched: number; attribution: string }>(
      `/gis/osm-pois${q ? `?${q}` : ""}`
    );
  },
  getAnalyticsOverview: () =>
    fetchJson<{
      kpis: {
        total_kecamatan: number;
        total_osm_pois: number;
        total_google_place_ids: number;
        corridor_counts: Record<string, number>;
        north_urban_vs_c3_marcos_ratio: number;
        kunreview_count: number;
        kunreview_mean_rating: number | null;
      };
      corridor_stats: Array<Record<string, string>>;
      osm_vgi_anomalies: import("./types").KecamatanProfile[];
      dominant_categories: Array<{ category: string; count: number }>;
      kecamatan_rows: import("./types").KecamatanProfile[];
    }>("/analytics/overview"),
  compareKecamatan: (ids: string[]) =>
    fetchJson<{
      destinations: import("./types").KecamatanProfile[];
      radar_series: Array<Record<string, string | number>>;
    }>(`/analytics/compare?ids=${encodeURIComponent(ids.join(","))}`),
  getMcdmRankings: (alpha = 0.5) =>
    fetchJson<import("./types").McdmRankingsResponse>(`/mcdm/rankings?alpha=${alpha}`),
  simulateWhatIf: (body: {
    alpha: number;
    overrides: Array<{ destination_id: string; criteria: Record<string, number> }>;
  }) =>
    fetchJson<{
      alpha: number;
      weights: import("./types").McdmRankingsResponse["weights"];
      changed_destinations: Array<{
        destination_id: string;
        kecamatan: string;
        baseline: { marcos_rank: number; marcos_score: number; topsis_rank: number; mabac_rank: number };
        simulated: { marcos_rank: number; marcos_score: number; topsis_rank: number; mabac_rank: number };
        delta: {
          marcos_rank_change: number;
          marcos_score_change: number;
          topsis_rank_change: number;
          mabac_rank_change: number;
        };
      }>;
      rankings: import("./types").McdmRankingsResponse["rankings"];
    }>("/mcdm/simulate", { method: "POST", body: JSON.stringify(body) }),
  listScenarios: () =>
    fetchJson<{
      scenarios: Array<{
        scenario_id: string;
        name: string;
        description: string;
        alpha: number;
        overrides: Array<{ destination_id: string; criteria: Record<string, number> }>;
        result_summary: Record<string, unknown>;
        created_at_utc: string;
      }>;
    }>("/mcdm/scenarios"),
  createScenario: (body: {
    name: string;
    description: string;
    alpha: number;
    overrides: Array<{ destination_id: string; criteria: Record<string, number> }>;
  }) => fetchJson<{ scenario_id: string }>("/mcdm/scenarios", { method: "POST", body: JSON.stringify(body) }),
  deleteScenario: (id: string) =>
    fetchJson<{ deleted: boolean }>(`/mcdm/scenarios/${encodeURIComponent(id)}`, { method: "DELETE" }),
  getPolicyCorpus: (destinationId?: string) =>
    fetchJson<{ total: number; documents: import("./types").PolicyDoc[] }>(
      `/policies/corpus${destinationId ? `?destination_id=${encodeURIComponent(destinationId)}` : ""}`
    ),
  getPolicyPdfs: () =>
    fetchJson<{
      pdfs: Array<{ filename: string; title: string; exists: boolean; size_bytes: number; pdf_url: string }>;
    }>("/policies/pdfs"),
  getRagModels: () => fetchJson<import("./types").RagModelsResponse>("/rag/models"),
  getVectorIndexStatus: () => fetchJson<import("./types").VectorIndexStatusResponse>("/index/status"),
  startVectorIndexBuild: (body: { filenames?: string[] | null; force?: boolean }) =>
    fetchJson<import("./types").VectorIndexJob>("/index/build", {
      method: "POST",
      body: JSON.stringify(body),
    }),
  startVectorIndexBuildSingle: (filename: string, force = false) =>
    fetchJson<import("./types").VectorIndexJob>(
      `/index/build/${encodeURIComponent(filename)}?force=${force ? "true" : "false"}`,
      { method: "POST" }
    ),
  getVectorIndexJob: (jobId: string) =>
    fetchJson<import("./types").VectorIndexJob>(`/index/jobs/${encodeURIComponent(jobId)}`),
  searchVectorIndex: (body: {
    query: string;
    top_k?: number;
    filename?: string | null;
    retrieval_mode?: "hybrid" | "dense" | "bm25";
    include_policy_corpus?: boolean;
  }) =>
    fetchJson<import("./types").VectorIndexSearchResponse>("/index/search", {
      method: "POST",
      body: JSON.stringify(body),
    }),
  getRecommendations: (corridorId?: string) =>
    fetchJson<{ total: number; recommendations: Array<Record<string, unknown>> }>(
      `/recommendations${corridorId ? `?corridor_id=${encodeURIComponent(corridorId)}` : ""}`
    ),
  listSnapshots: () =>
    fetchJson<{ snapshots: Array<Record<string, unknown>> }>("/monitoring/snapshots"),
  createSnapshot: (body: { label: string; period_tag: string; alpha: number; notes: string; include_kunreview: boolean }) =>
    fetchJson<{ snapshot_id: string }>("/monitoring/snapshots", { method: "POST", body: JSON.stringify(body) }),
  getKunReviewSummary: () =>
    fetchJson<{
      total_submissions: number;
      unique_kecamatan: number;
      total_pii_redacted: number;
      mean_rating: number | null;
      per_kecamatan: Array<{
        destination_id: string;
        kecamatan: string;
        count: number;
        mean_rating: number;
        pii_redacted_count: number;
      }>;
      recent_submissions: Array<Record<string, unknown>>;
    }>("/kunreview/summary"),
  submitKunReview: (body: {
    destination_id: string;
    rating_1_5: number;
    review_text: string;
    visit_date: string;
    aspect_labels: string;
    consent_confirmed: boolean;
  }) => fetchJson<Record<string, unknown>>("/kunreview/submissions", { method: "POST", body: JSON.stringify(body) }),
  getBenchmarkQueries: () =>
    fetchJson<{
      total: number;
      queries: Array<{
        query_id: string;
        theme_group: string;
        theme_label: string;
        spatial_destination_id: string | null;
        query: string;
        relevant_doc_ids: string[];
      }>;
    }>("/benchmark/queries"),
  listBenchmarkRuns: () =>
    fetchJson<{ runs: import("./types").BenchmarkRun[] }>("/benchmark/runs"),
  getBenchmarkRunDetail: (runId: string) =>
    fetchJson<import("./types").BenchmarkRun & { items: Array<Record<string, unknown>> }>(
      `/benchmark/runs/${encodeURIComponent(runId)}`
    ),
  startBenchmarkRun: (body: {
    run_name: string;
    models: string[];
    retrieval_modes: string[];
    smoke_limit: number;
  }) => fetchJson<{ run_id: string; total_items: number }>("/benchmark/runs", { method: "POST", body: JSON.stringify(body) }),
};

export interface StreamHandlers {
  onRetrieval: (data: {
    destination_profile: import("./types").KecamatanProfile | null;
    retrieved_hits: import("./types").RagHit[];
    retrieval_ms: number;
    provider?: string;
    model?: string | null;
    route?: import("./types").RagRoute;
    route_reason?: string;
    abstained?: boolean;
    relevance_status?: import("./types").RelevanceStatus;
    detected_destination_id?: string | null;
    detected_corridors?: string[];
  }) => void;
  onToken: (delta: string) => void;
  onVerification: (ver: import("./types").VerificationResult) => void;
  onDone: (telemetry: import("./types").TelemetryResult) => void;
  onError: (err: {
    code?: string;
    message: string;
    fallback_mode?: string;
    fallback_summary?: string;
    fallback_streamed?: boolean;
  }) => void;
}

export async function streamRagQuery(
  payload: {
    question: string;
    destination_id: string | null;
    mode: "strict_retrieval" | "slm_synthesis";
    provider?: "ollama" | "openai" | null;
    model: string | null;
    retrieval_mode: "hybrid" | "hybrid_rerank" | "bm25" | "dense";
    top_k: number;
  },
  handlers: StreamHandlers,
  signal?: AbortSignal
): Promise<void> {
  const resp = await fetch(`${BASE}/rag/query/stream`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    signal,
  });

  if (!resp.ok || !resp.body) {
    let msg = `HTTP ${resp.status}`;
    try {
      const errJson = await resp.json();
      msg = errJson?.error?.message || msg;
    } catch {
      // ignore
    }
    throw new Error(msg);
  }

  const reader = resp.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    let sepIdx = buffer.indexOf("\n\n");
    while (sepIdx !== -1) {
      const block = buffer.slice(0, sepIdx).trim();
      buffer = buffer.slice(sepIdx + 2);
      if (block) {
        let evName = "message";
        const dataLines: string[] = [];
        for (const line of block.split(/\r?\n/)) {
          if (line.startsWith("event:")) {
            evName = line.slice(6).trim();
          } else if (line.startsWith("data:")) {
            dataLines.push(line.slice(5).trim());
          }
        }
        if (dataLines.length > 0) {
          const parsed = JSON.parse(dataLines.join("\n"));
          if (evName === "retrieval") handlers.onRetrieval(parsed);
          else if (evName === "token") handlers.onToken(parsed.delta || "");
          else if (evName === "verification") handlers.onVerification(parsed);
          else if (evName === "done") handlers.onDone(parsed.telemetry);
          else if (evName === "error") handlers.onError(parsed);
        }
      }
      sepIdx = buffer.indexOf("\n\n");
    }
  }
}
