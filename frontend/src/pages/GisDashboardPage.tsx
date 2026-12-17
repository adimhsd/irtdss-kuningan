import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { Layers, MessageSquareText, SlidersHorizontal, AlertTriangle, ShieldAlert, Flame, TreePine, FileText } from "lucide-react";
import { api } from "../api/client";
import { MapView, type ChoroplethMetric } from "../components/MapView";
import { PdfViewerModal } from "../components/PdfViewerModal";

interface Props {
  selectedId: string;
  onSelectId: (id: string) => void;
  onNavigateRag: (id: string) => void;
  onNavigateWhatIf: (id: string) => void;
}

const BUCKET_OPTIONS = [
  { value: "", label: "Semua Klaster (361 Titik)" },
  { value: "tourism_cluster", label: "Daya Tarik Wisata" },
  { value: "accommodation", label: "Akomodasi" },
  { value: "fnb", label: "Kuliner (F&B)" },
  { value: "transport_access", label: "Akses Transportasi" },
  { value: "health_safety", label: "Kesehatan & Keamanan" },
  { value: "other", label: "Fasilitas Lainnya" },
];

export function GisDashboardPage({ selectedId, onSelectId, onNavigateRag, onNavigateWhatIf }: Props) {
  const [metric, setMetric] = useState<ChoroplethMetric>("marcos_score");
  const [showOsmLayer, setShowOsmLayer] = useState(true);
  const [showHazardOverlay, setShowHazardOverlay] = useState(true);
  const [osmBucket, setOsmBucket] = useState("");
  const [pdfModal, setPdfModal] = useState<{ filename: string; title: string; section: string } | null>(null);

  const kecGeoQ = useQuery({ queryKey: ["gis-kecamatan"], queryFn: api.getKecamatanGeoJson });
  const osmQ = useQuery({
    queryKey: ["gis-osm", osmBucket],
    queryFn: () => api.getOsmPois({ bucket: osmBucket || undefined, limit: 500 }),
  });
  const detailQ = useQuery({
    queryKey: ["gis-detail", selectedId],
    queryFn: () => api.getKecamatanDetail(selectedId),
    enabled: Boolean(selectedId),
  });

  const detail = detailQ.data;
  const prof = detail?.profile;

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-200 bg-white p-3.5 shadow-xs">
        <div>
          <h2 className="text-base font-bold text-slate-900">Peta Spasial Pariwisata Kabupaten Kuningan (32 Kecamatan)</h2>
          <p className="text-xs text-slate-600">
            Klik poligon kecamatan mana saja (contoh: Cibingbin di timur atau Kuningan di tengah) untuk membedah profil spasial dan dasar hukum.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <label className="text-xs font-medium text-slate-700">
            Pewarnaan Peta:
            <select
              value={metric}
              onChange={(e) => setMetric(e.target.value as ChoroplethMetric)}
              className="ml-1.5 rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs font-medium"
            >
              <option value="marcos_score">Skor MARCOS</option>
              <option value="corridor_id">Koridor (C1 / C2 / C3)</option>
              <option value="nearest_health_km">Jarak Kesehatan Terdekat (km)</option>
              <option value="poi_count_3km">Kepadatan POI OSM (3 km)</option>
              <option value="zone_google_total_reviews">Total Ulasan Zona (Agregat)</option>
            </select>
          </label>
          <button
            onClick={() => setShowOsmLayer((v) => !v)}
            className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-xs font-medium ${
              showOsmLayer ? "border-teal-600 bg-teal-50 text-teal-800" : "border-slate-300 bg-white text-slate-700"
            }`}
          >
            <Layers className="h-3.5 w-3.5" />
            Titik OSM ({osmQ.data?.total_matched ?? 361})
          </button>
          {showOsmLayer && (
            <select
              value={osmBucket}
              onChange={(e) => setOsmBucket(e.target.value)}
              className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs"
            >
              {BUCKET_OPTIONS.map((opt) => (
                <option key={opt.value} value={opt.value}>
                  {opt.label}
                </option>
              ))}
            </select>
          )}
          <button
            onClick={() => setShowHazardOverlay((v) => !v)}
            className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-xs font-medium ${
              showHazardOverlay ? "border-amber-600 bg-amber-50 text-amber-900" : "border-slate-300 bg-white text-slate-700"
            }`}
          >
            <AlertTriangle className="h-3.5 w-3.5" />
            Zonasi & Bencana
          </button>
        </div>
      </div>

      <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
        <div className="lg:col-span-7 xl:col-span-8 rounded-xl border border-slate-200 bg-white p-3 shadow-xs">
          <div className="h-[560px]">
            <MapView
              kecamatanGeoJson={kecGeoQ.data}
              osmPoisGeoJson={osmQ.data}
              metric={metric}
              showOsmLayer={showOsmLayer}
              showHazardOverlay={showHazardOverlay}
              selectedId={selectedId}
              onSelectKecamatan={onSelectId}
            />
          </div>
        </div>

        <div className="lg:col-span-5 xl:col-span-4 space-y-3 rounded-xl border border-slate-200 bg-white p-4 shadow-xs overflow-y-auto max-h-[610px]">
          {detailQ.isLoading || !prof ? (
            <div className="py-12 text-center text-sm text-slate-500">Memuat profil kecamatan...</div>
          ) : (
            <>
              <div className="flex items-start justify-between gap-2 border-b border-slate-100 pb-3">
                <div>
                  <span className="inline-block rounded-md bg-slate-100 px-2 py-0.5 text-[11px] font-semibold text-slate-700">
                    {prof.destination_id} | {prof.kecamatan_code}
                  </span>
                  <h3 className="mt-1 text-lg font-bold text-slate-900">Kecamatan {prof.kecamatan}</h3>
                  <p className="text-xs text-slate-600">
                    Koridor <strong>{prof.corridor_id}</strong>: {prof.corridor_name}
                  </p>
                </div>
                <div className="text-right">
                  <div className="text-[11px] uppercase tracking-wide text-slate-500">Peringkat MARCOS</div>
                  <div className="text-2xl font-extrabold text-teal-700">#{prof.marcos_rank}</div>
                  <div className="text-xs text-slate-600">Skor: {prof.marcos_score.toFixed(4)}</div>
                </div>
              </div>

              <div className="flex flex-wrap gap-1.5">
                {prof.is_tngc_art31 && (
                  <span className="inline-flex items-center gap-1 rounded-full bg-emerald-100 px-2.5 py-0.5 text-[11px] font-semibold text-emerald-800">
                    <TreePine className="h-3 w-3" /> Konservasi TNGC (Ps. 31)
                  </span>
                )}
                {prof.is_landslide_art32 && (
                  <span className="inline-flex items-center gap-1 rounded-full bg-rose-100 px-2.5 py-0.5 text-[11px] font-semibold text-rose-800">
                    <ShieldAlert className="h-3 w-3" /> Rawan Longsor (Ps. 32)
                  </span>
                )}
                {prof.is_geothermal_ksk && (
                  <span className="inline-flex items-center gap-1 rounded-full bg-amber-100 px-2.5 py-0.5 text-[11px] font-semibold text-amber-800">
                    <Flame className="h-3 w-3" /> KSK Panas Bumi
                  </span>
                )}
                {prof.osm_vgi_anomaly_flag !== "normal" && (
                  <span className="inline-flex items-center gap-1 rounded-full bg-purple-100 px-2.5 py-0.5 text-[11px] font-semibold text-purple-800">
                    Anomali VGI OSM: {prof.osm_vgi_anomaly_flag}
                  </span>
                )}
              </div>

              <div className="grid grid-cols-3 gap-2 rounded-lg bg-slate-50 p-2.5 text-center border border-slate-100">
                <div>
                  <div className="text-[11px] text-slate-500">MARCOS</div>
                  <div className="text-sm font-bold text-slate-900">#{prof.marcos_rank} ({prof.marcos_score.toFixed(4)})</div>
                </div>
                <div>
                  <div className="text-[11px] text-slate-500">TOPSIS</div>
                  <div className="text-sm font-bold text-slate-900">#{prof.topsis_rank} ({prof.topsis_score.toFixed(4)})</div>
                </div>
                <div>
                  <div className="text-[11px] text-slate-500">MABAC</div>
                  <div className="text-sm font-bold text-slate-900">#{prof.mabac_rank} ({prof.mabac_score.toFixed(4)})</div>
                </div>
              </div>

              <div className="rounded-lg border border-blue-100 bg-blue-50/60 p-3 space-y-1.5">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-bold text-blue-950">Agregat Zona Kecamatan (ToS-Compliant)</span>
                  <span className="text-[10px] font-medium text-blue-800 bg-blue-100 px-1.5 py-0.5 rounded">Level: {prof.google_aggregation_level}</span>
                </div>
                <div className="grid grid-cols-2 gap-2 text-xs text-slate-700">
                  <div>Lokasi Komersial: <strong>{prof.zone_google_poi_count}</strong></div>
                  <div>Rata-rata Rating: <strong>{prof.zone_google_mean_rating.toFixed(2)}</strong></div>
                  <div>Total Ulasan Zona: <strong>{prof.zone_google_total_reviews.toLocaleString("id-ID")}</strong></div>
                  <div>Kategori Dominan: <strong>{prof.dominant_category || "-"}</strong></div>
                </div>
              </div>

              <div className="space-y-1.5 text-xs">
                <div className="font-bold text-slate-800">Indikator Infrastruktur Terbuka (OSM) vs Median Kabupaten</div>
                <div className="grid grid-cols-2 gap-2">
                  <div className="rounded-lg border border-slate-200 p-2">
                    <div className="text-slate-500">POI Radius 3 km</div>
                    <div className="text-sm font-bold text-slate-900">
                      {prof.poi_count_3km} <span className="text-[11px] font-normal text-slate-500">(med: {detail.county_medians.poi_count_3km})</span>
                    </div>
                  </div>
                  <div className="rounded-lg border border-slate-200 p-2">
                    <div className="text-slate-500">Jarak Faskes Terdekat</div>
                    <div className="text-sm font-bold text-slate-900">
                      {prof.nearest_health_km.toFixed(2)} km <span className="text-[11px] font-normal text-slate-500">(med: {detail.county_medians.nearest_health_km})</span>
                    </div>
                  </div>
                  <div className="rounded-lg border border-slate-200 p-2">
                    <div className="text-slate-500">Akomodasi (3 km / Terdekat)</div>
                    <div className="text-sm font-bold text-slate-900">
                      {prof.accommodation_3km} / {prof.nearest_accommodation_km.toFixed(2)} km
                    </div>
                  </div>
                  <div className="rounded-lg border border-slate-200 p-2">
                    <div className="text-slate-500">Akses Transportasi 3 km</div>
                    <div className="text-sm font-bold text-slate-900">{prof.transport_access_3km} titik</div>
                  </div>
                </div>
              </div>

              <div className="grid grid-cols-2 gap-2 pt-1">
                <button
                  onClick={() => onNavigateRag(prof.destination_id)}
                  className="inline-flex items-center justify-center gap-1.5 rounded-lg bg-teal-700 px-3 py-2 text-xs font-semibold text-white hover:bg-teal-800"
                >
                  <MessageSquareText className="h-3.5 w-3.5" />
                  Tanya AI Kecamatan Ini
                </button>
                <button
                  onClick={() => onNavigateWhatIf(prof.destination_id)}
                  className="inline-flex items-center justify-center gap-1.5 rounded-lg border border-teal-700 bg-white px-3 py-2 text-xs font-semibold text-teal-800 hover:bg-teal-50"
                >
                  <SlidersHorizontal className="h-3.5 w-3.5" />
                  Simulasikan What-If
                </button>
              </div>

              {detail.related_policy_docs.length > 0 && (
                <div className="border-t border-slate-100 pt-2 space-y-1.5">
                  <div className="text-xs font-bold text-slate-800">Rujukan Peraturan Terkait</div>
                  {detail.related_policy_docs.slice(0, 3).map((doc) => (
                    <div key={doc.doc_id} className="rounded-lg border border-slate-200 bg-slate-50 p-2 text-xs">
                      <div className="flex items-center justify-between gap-2">
                        <span className="font-bold text-teal-800">[{doc.doc_id}] {doc.article_section}</span>
                        {doc.pdf_filename && (
                          <button
                            onClick={() =>
                              setPdfModal({
                                filename: doc.pdf_filename!,
                                title: doc.document_ref,
                                section: doc.article_section,
                              })
                            }
                            className="inline-flex items-center gap-1 text-[11px] font-semibold text-blue-700 hover:underline"
                          >
                            <FileText className="h-3 w-3" /> Buka PDF
                          </button>
                        )}
                      </div>
                      <p className="mt-1 text-slate-600 line-clamp-2">{doc.text}</p>
                    </div>
                  ))}
                </div>
              )}
            </>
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
