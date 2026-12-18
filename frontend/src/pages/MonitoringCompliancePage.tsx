import { useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Download, Printer, Plus, ShieldCheck, ShieldAlert, Send, FileText, Lock } from "lucide-react";
import { api } from "../api/client";
import { PdfViewerModal } from "../components/PdfViewerModal";

interface Props {
  publicDemoMode?: boolean;
}

export function MonitoringCompliancePage({ publicDemoMode = false }: Props) {
  const qc = useQueryClient();
  const [corridorFilter, setCorridorFilter] = useState("");
  const [snapLabel, setSnapLabel] = useState("Evaluasi Triwulan 2027-Q1");
  const [snapPeriod, setSnapPeriod] = useState("2027-Q1");
  const [krDestId, setKrDestId] = useState("KEC_CIBINGBIN");
  const [krRating, setKrRating] = useState(5);
  const [krDate, setKrDate] = useState("2026-12-17");
  const [krAspects, setKrAspects] = useState("kebersihan;akses;fasilitas");
  const [krText, setKrText] = useState("");
  const [krConsent, setKrConsent] = useState(false);
  const [krNotice, setKrNotice] = useState<string | null>(null);
  const [pdfModal, setPdfModal] = useState<{ filename: string; title: string; section: string } | null>(null);

  const recQ = useQuery({
    queryKey: ["recommendations", corridorFilter],
    queryFn: () => api.getRecommendations(corridorFilter || undefined),
  });
  const snapQ = useQuery({ queryKey: ["monitoring-snapshots"], queryFn: api.listSnapshots });
  const auditQ = useQuery({ queryKey: ["compliance-audit"], queryFn: api.getComplianceAudit });
  const krQ = useQuery({ queryKey: ["kunreview-summary"], queryFn: api.getKunReviewSummary });
  const ovQ = useQuery({ queryKey: ["analytics-overview"], queryFn: api.getAnalyticsOverview });

  const snapMut = useMutation({
    mutationFn: api.createSnapshot,
    onSuccess: () => qc.invalidateQueries({ queryKey: ["monitoring-snapshots"] }),
  });

  const krMut = useMutation({
    mutationFn: api.submitKunReview,
    onSuccess: (res) => {
      qc.invalidateQueries({ queryKey: ["kunreview-summary"] });
      qc.invalidateQueries({ queryKey: ["analytics-overview"] });
      setKrText("");
      setKrNotice(
        `Tersimpan (${String(res.review_id)}). PII diredaksi: ${String(res.pii_redacted_count)} entri, Bahasa: ${String(res.language_variant)}.`
      );
    },
    onError: (err) => {
      setKrNotice(`Gagal: ${err instanceof Error ? err.message : String(err)}`);
    },
  });

  const audit = auditQ.data;
  const tracker = audit?.place_id_refresh_tracker;

  return (
    <div className="space-y-5">
      <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-base font-bold text-slate-900">Matriks Rekomendasi Kebijakan Dua Jalur (13 Klaster E3)</h2>
            <p className="text-xs text-slate-600">
              Menyeimbangkan konservasi koridor utama (Top-10 MARCOS Leader) dan percepatan pemerataan selatan-timur (C3).
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2 no-print">
            <select
              value={corridorFilter}
              onChange={(e) => setCorridorFilter(e.target.value)}
              className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs"
            >
              <option value="">Semua Koridor (13)</option>
              <option value="C1">Koridor C1 (Konservasi Ciremai)</option>
              <option value="C2">Koridor C2 (Kota & Penyangga)</option>
              <option value="C3">Koridor C3 (Pemerataan Selatan-Timur)</option>
            </select>
            <a
              href="/api/v1/recommendations?format=csv"
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-semibold text-slate-800 hover:bg-slate-50"
            >
              <Download className="h-3.5 w-3.5" /> Unduh CSV
            </a>
            <button
              onClick={() => window.print()}
              className="inline-flex items-center gap-1.5 rounded-lg bg-teal-700 px-3 py-1.5 text-xs font-semibold text-white hover:bg-teal-800"
            >
              <Printer className="h-3.5 w-3.5" /> Cetak Ringkasan Rapat
            </button>
          </div>
        </div>

        <div className="overflow-x-auto max-h-96">
          <table className="w-full text-left text-xs">
            <thead className="sticky top-0 bg-slate-50 text-slate-700 border-b border-slate-200">
              <tr>
                <th className="px-2.5 py-2">Jalur Prioritas</th>
                <th className="px-2.5 py-2">Kecamatan</th>
                <th className="px-2.5 py-2">Rank</th>
                <th className="px-2.5 py-2">Rekomendasi Aksi Kebijakan</th>
                <th className="px-2.5 py-2">Dasar Hukum (Klik Buka PDF)</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {(recQ.data?.recommendations || []).map((raw) => {
                const r = raw as Record<string, unknown>;
                const cited = (r.cited_documents as Array<Record<string, string | null>>) || [];
                return (
                  <tr key={String(r.destination_id)}>
                    <td className="px-2.5 py-2 font-medium">{String(r.priority_tier)}</td>
                    <td className="px-2.5 py-2 font-bold">
                      {String(r.kecamatan)} ({String(r.corridor_id)})
                    </td>
                    <td className="px-2.5 py-2">#{String(r.marcos_rank)}</td>
                    <td className="px-2.5 py-2 text-slate-700 max-w-md">{String(r.dmo_policy_action_en)}</td>
                    <td className="px-2.5 py-2 space-y-1">
                      <div className="flex flex-wrap gap-1">
                        {cited.map((cd) => (
                          <button
                            key={String(cd.doc_id)}
                            disabled={!cd.pdf_filename}
                            onClick={() =>
                              cd.pdf_filename &&
                              setPdfModal({
                                filename: cd.pdf_filename,
                                title: cd.document_ref || String(cd.doc_id),
                                section: cd.article_section || "",
                              })
                            }
                            className="inline-flex items-center gap-1 rounded bg-blue-50 px-1.5 py-0.5 text-[11px] font-semibold text-blue-800 hover:bg-blue-100 disabled:bg-slate-100 disabled:text-slate-600"
                          >
                            <FileText className="h-3 w-3" /> [{String(cd.doc_id)}]
                          </button>
                        ))}
                      </div>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        <div className="lg:col-span-6 rounded-xl border border-slate-200 bg-white p-4 shadow-xs space-y-3">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-bold text-slate-900">Panel Audit Kepatuhan ToS Google & ODbL 1.0</h3>
            {audit && (
              <span
                className={`inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 text-xs font-bold ${
                  audit.status === "PASS" ? "bg-emerald-100 text-emerald-800" : "bg-rose-100 text-rose-800"
                }`}
              >
                {audit.status === "PASS" ? <ShieldCheck className="h-3.5 w-3.5" /> : <ShieldAlert className="h-3.5 w-3.5" />}
                {audit.status}
              </span>
            )}
          </div>

          {tracker && (
            <div className="grid grid-cols-4 gap-2 rounded-lg bg-slate-50 p-2.5 text-center text-xs border border-slate-200">
              <div>
                <div className="text-slate-500">Total Place ID</div>
                <div className="font-bold">{tracker.total_place_ids.toLocaleString("id-ID")}</div>
              </div>
              <div>
                <div className="text-slate-500">Masih Berlaku</div>
                <div className="font-bold text-emerald-700">{tracker.valid_count.toLocaleString("id-ID")}</div>
              </div>
              <div>
                <div className="text-slate-500">Jatuh Tempo &lt;30h</div>
                <div className="font-bold text-amber-700">{tracker.due_within_30_days}</div>
              </div>
              <div>
                <div className="text-slate-500">Kedaluwarsa</div>
                <div className="font-bold text-rose-700">{tracker.expired_count}</div>
              </div>
            </div>
          )}

          <div className="space-y-1.5 text-xs">
            {(audit?.checks || []).map((c) => (
              <div key={c.check} className="flex items-center justify-between rounded-lg border border-slate-100 bg-slate-50 px-2.5 py-1.5">
                <span className="font-mono text-[11px] font-semibold text-slate-800">{c.check}</span>
                <span
                  className={`rounded px-2 py-0.5 text-[11px] font-bold ${
                    c.status === "PASS"
                      ? "bg-emerald-100 text-emerald-800"
                      : c.status === "SKIP"
                      ? "bg-slate-200 text-slate-700"
                      : "bg-rose-100 text-rose-800"
                  }`}
                >
                  {c.status}
                </span>
              </div>
            ))}
          </div>

          <div className="border-t border-slate-100 pt-3 space-y-2">
            <h4 className="text-xs font-bold text-slate-800">Snapshot Monitoring Berkala (SQLite)</h4>
            {publicDemoMode ? (
              <div className="flex items-center gap-1.5 rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1.5 text-[11px] text-slate-600">
                <Lock className="h-3.5 w-3.5 text-slate-500 shrink-0" />
                Pembuatan snapshot baru dikunci untuk admin pada mode demo publik; daftar snapshot di bawah bersifat baca-saja.
              </div>
            ) : (
              <div className="flex flex-wrap gap-2 text-xs">
                <input
                  type="text"
                  value={snapLabel}
                  onChange={(e) => setSnapLabel(e.target.value)}
                  className="flex-1 rounded-lg border border-slate-300 px-2.5 py-1.5"
                  placeholder="Label snapshot"
                />
                <input
                  type="text"
                  value={snapPeriod}
                  onChange={(e) => setSnapPeriod(e.target.value)}
                  className="w-28 rounded-lg border border-slate-300 px-2.5 py-1.5"
                  placeholder="2027-Q1"
                />
                <button
                  onClick={() =>
                    snapMut.mutate({
                      label: snapLabel,
                      period_tag: snapPeriod,
                      alpha: 0.5,
                      notes: "Snapshot monitoring dari UI IRTDSS.",
                      include_kunreview: true,
                    })
                  }
                  disabled={snapMut.isPending}
                  className="inline-flex items-center gap-1 rounded-lg bg-teal-700 px-3 py-1.5 font-semibold text-white hover:bg-teal-800"
                >
                  <Plus className="h-3.5 w-3.5" /> Buat Snapshot
                </button>
              </div>
            )}
            <div className="space-y-1 max-h-36 overflow-y-auto text-xs">
              {(snapQ.data?.snapshots || []).map((s) => (
                <div key={String(s.snapshot_id)} className="flex items-center justify-between rounded border border-slate-200 px-2.5 py-1.5">
                  <div>
                    <div className="font-semibold text-slate-900">{String(s.label)}</div>
                    <div className="text-[11px] text-slate-500">
                      {String(s.snapshot_id)} | Periode {String(s.period_tag)} | {String(s.destination_count)} kec
                    </div>
                  </div>
                  <div className="text-right font-mono text-[11px]">
                    Mean MARCOS: {Number(s.mean_marcos_score || 0).toFixed(4)}
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>

        <div className="lg:col-span-6 rounded-xl border border-slate-200 bg-white p-4 shadow-xs space-y-3">
          <div className="flex items-center justify-between">
            <div>
              <h3 className="text-sm font-bold text-slate-900">Portal Input Survei Primer KunReview (CC-BY-4.0)</h3>
              <p className="text-xs text-slate-600">
                Wajib persetujuan responden; email, nomor HP, dan NIK 16-digit otomatis disamarkan sebelum disimpan.
              </p>
            </div>
            <a
              href="/api/v1/kunreview/summary?format=csv"
              className="inline-flex items-center gap-1 rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-50"
            >
              <Download className="h-3.5 w-3.5" /> Ekspor CSV
            </a>
          </div>

          <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-3 text-xs">
            <label className="block font-medium text-slate-700">
              Kecamatan Tujuan:
              <select
                value={krDestId}
                onChange={(e) => setKrDestId(e.target.value)}
                className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-2 py-1.5"
              >
                {(ovQ.data?.kecamatan_rows || []).map((k) => (
                  <option key={k.destination_id} value={k.destination_id}>
                    {k.kecamatan}
                  </option>
                ))}
              </select>
            </label>
            <label className="block font-medium text-slate-700">
              Rating (1-5):
              <select
                value={krRating}
                onChange={(e) => setKrRating(Number(e.target.value))}
                className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-2 py-1.5"
              >
                {[5, 4, 3, 2, 1].map((n) => (
                  <option key={n} value={n}>
                    {n} Bintang
                  </option>
                ))}
              </select>
            </label>
            <label className="block font-medium text-slate-700">
              Tanggal Kunjungan:
              <input
                type="date"
                value={krDate}
                onChange={(e) => setKrDate(e.target.value)}
                className="mt-1 w-full rounded-lg border border-slate-300 px-2 py-1.5"
              />
            </label>
          </div>

          <label className="block text-xs font-medium text-slate-700">
            Aspek Penilaian (pisahkan dengan titik koma):
            <input
              type="text"
              value={krAspects}
              onChange={(e) => setKrAspects(e.target.value)}
              className="mt-1 w-full rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs"
            />
          </label>

          <label className="block text-xs font-medium text-slate-700">
            Ulasan Wisatawan (minimal 10 karakter):
            <textarea
              rows={3}
              value={krText}
              onChange={(e) => setKrText(e.target.value)}
              placeholder="Tuliskan pengalaman wisata Anda di kecamatan ini..."
              className="mt-1 w-full rounded-lg border border-slate-300 px-2.5 py-1.5 text-xs"
            />
          </label>

          <label className="flex items-start gap-2 text-xs text-slate-700">
            <input
              type="checkbox"
              checked={krConsent}
              onChange={(e) => setKrConsent(e.target.checked)}
              className="mt-0.5 accent-teal-700"
            />
            <span>Responden menyetujui publikasi anonim berlisensi CC-BY-4.0 (consent_confirmed = true).</span>
          </label>

          <div className="flex items-center justify-between gap-2">
            {publicDemoMode ? (
              <span className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1.5 text-[11px] text-slate-600">
                <Lock className="h-3.5 w-3.5 text-slate-500 shrink-0" />
                Pengiriman survei baru dikunci untuk admin pada mode demo publik.
              </span>
            ) : (
              <button
                onClick={() =>
                  krMut.mutate({
                    destination_id: krDestId,
                    rating_1_5: krRating,
                    review_text: krText,
                    visit_date: krDate,
                    aspect_labels: krAspects,
                    consent_confirmed: krConsent,
                  })
                }
                disabled={krMut.isPending || krText.trim().length < 10}
                className="inline-flex items-center gap-1.5 rounded-lg bg-teal-700 px-3.5 py-2 text-xs font-semibold text-white hover:bg-teal-800 disabled:opacity-50"
              >
                <Send className="h-3.5 w-3.5" /> Simpan Survei KunReview
              </button>
            )}
            <span className="text-xs text-slate-600">
              Total masuk: <strong>{krQ.data?.total_submissions ?? 0}</strong> | PII diredaksi: <strong>{krQ.data?.total_pii_redacted ?? 0}</strong>
            </span>
          </div>

          {krNotice && (
            <div className="rounded-lg border border-teal-200 bg-teal-50 p-2 text-xs text-teal-900">{krNotice}</div>
          )}

          {krQ.data && krQ.data.recent_submissions.length > 0 && (
            <div className="space-y-1 max-h-32 overflow-y-auto border-t border-slate-100 pt-2 text-xs">
              {krQ.data.recent_submissions.slice(0, 5).map((item) => (
                <div key={String(item.review_id)} className="rounded bg-slate-50 px-2.5 py-1.5">
                  <div className="flex justify-between font-semibold">
                    <span>{String(item.kecamatan)} ({String(item.rating_1_5)}/5)</span>
                    <span className="text-[11px] text-slate-500">PII redacted: {String(item.pii_redacted_count)}</span>
                  </div>
                  <p className="text-slate-600">{String(item.review_text_clean)}</p>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>

      <PdfViewerModal
        filename={pdfModal?.filename ?? null}
        title={pdfModal?.title}
        articleSection={pdfModal?.section}
        onClose={() => setPdfModal(null)}
      />
    </div>
  );
}
