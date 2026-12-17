import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer } from "recharts";
import { api } from "../api/client";
import { RadarCompareChart } from "../components/RadarCompareChart";

export function AnalyticsPage() {
  const [selectedIds, setSelectedIds] = useState<string[]>([
    "KEC_KUNINGAN",
    "KEC_JALAKSANA",
    "KEC_CIBINGBIN",
  ]);
  const [indicatorFilter, setIndicatorFilter] = useState("marcos_score");

  const overviewQ = useQuery({ queryKey: ["analytics-overview"], queryFn: api.getAnalyticsOverview });
  const compareQ = useQuery({
    queryKey: ["analytics-compare", selectedIds.join(",")],
    queryFn: () => api.compareKecamatan(selectedIds),
    enabled: selectedIds.length >= 2 && selectedIds.length <= 4,
  });

  const ov = overviewQ.data;
  const corridorRows = (ov?.corridor_stats || []).filter((r) => r.indicator === indicatorFilter);

  const toggleId = (did: string) => {
    setSelectedIds((prev) => {
      if (prev.includes(did)) {
        return prev.length > 2 ? prev.filter((x) => x !== did) : prev;
      }
      if (prev.length >= 4) {
        return [...prev.slice(1), did];
      }
      return [...prev, did];
    });
  };

  return (
    <div className="space-y-5">
      {ov && (
        <div className="grid grid-cols-2 gap-3 md:grid-cols-5">
          <div className="rounded-xl border border-slate-200 bg-white p-3.5 shadow-xs">
            <div className="text-xs text-slate-500">Cakupan Wilayah</div>
            <div className="mt-1 text-2xl font-extrabold text-slate-900">{ov.kpis.total_kecamatan}</div>
            <div className="text-[11px] text-slate-600">Kecamatan Kuningan</div>
          </div>
          <div className="rounded-xl border border-slate-200 bg-white p-3.5 shadow-xs">
            <div className="text-xs text-slate-500">Titik Terbuka OSM</div>
            <div className="mt-1 text-2xl font-extrabold text-teal-700">{ov.kpis.total_osm_pois}</div>
            <div className="text-[11px] text-slate-600">Lisensi ODbL 1.0</div>
          </div>
          <div className="rounded-xl border border-slate-200 bg-white p-3.5 shadow-xs">
            <div className="text-xs text-slate-500">Allowlist Place ID</div>
            <div className="mt-1 text-2xl font-extrabold text-slate-900">{ov.kpis.total_google_place_ids.toLocaleString("id-ID")}</div>
            <div className="text-[11px] text-slate-600">Agregasi level zona</div>
          </div>
          <div className="rounded-xl border border-slate-200 bg-white p-3.5 shadow-xs">
            <div className="text-xs text-slate-500">Rasio Skor C1/C2 vs C3</div>
            <div className="mt-1 text-2xl font-extrabold text-amber-700">{ov.kpis.north_urban_vs_c3_marcos_ratio}x</div>
            <div className="text-[11px] text-slate-600">Kesenjangan spasial</div>
          </div>
          <div className="rounded-xl border border-slate-200 bg-white p-3.5 shadow-xs">
            <div className="text-xs text-slate-500">Survei Primer KunReview</div>
            <div className="mt-1 text-2xl font-extrabold text-blue-700">{ov.kpis.kunreview_count}</div>
            <div className="text-[11px] text-slate-600">
              {ov.kpis.kunreview_mean_rating ? `Rata-rata rating ${ov.kpis.kunreview_mean_rating}/5` : "Belum ada responden"}
            </div>
          </div>
        </div>
      )}

      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        <div className="lg:col-span-6 rounded-xl border border-slate-200 bg-white p-4 shadow-xs space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="text-sm font-bold text-slate-900">Perbandingan Koridor C1, C2, dan C3</h3>
              <p className="text-xs text-slate-600">Median, rata-rata, dan koefisien ketimpangan Gini antar koridor.</p>
            </div>
            <select
              value={indicatorFilter}
              onChange={(e) => setIndicatorFilter(e.target.value)}
              className="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs"
            >
              <option value="marcos_score">Skor MARCOS</option>
              <option value="poi_count_3km">POI OSM 3 km</option>
              <option value="nearest_health_km">Jarak Faskes Terdekat (km)</option>
              <option value="zone_google_total_reviews">Total Ulasan Zona</option>
              <option value="accommodation_3km">Akomodasi 3 km</option>
            </select>
          </div>
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={corridorRows.map((r) => ({
                  corridor: r.corridor_id,
                  median: Number(r.median),
                  mean: Number(r.mean),
                  gini: Number(r.gini_coefficient),
                }))}
              >
                <CartesianGrid strokeDasharray="3 3" />
                <XAxis dataKey="corridor" />
                <YAxis />
                <Tooltip />
                <Legend />
                <Bar dataKey="median" name="Median" fill="#0f766e" />
                <Bar dataKey="mean" name="Rata-rata" fill="#2563eb" />
              </BarChart>
            </ResponsiveContainer>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="bg-slate-50 text-slate-600">
                <tr>
                  <th className="px-2 py-1.5">Koridor</th>
                  <th className="px-2 py-1.5">N</th>
                  <th className="px-2 py-1.5">Median</th>
                  <th className="px-2 py-1.5">IQR</th>
                  <th className="px-2 py-1.5">Gini</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {corridorRows.map((r) => (
                  <tr key={r.corridor_id}>
                    <td className="px-2 py-1.5 font-semibold">{r.corridor_id}</td>
                    <td className="px-2 py-1.5">{r.n}</td>
                    <td className="px-2 py-1.5">{r.median}</td>
                    <td className="px-2 py-1.5">{r.iqr}</td>
                    <td className="px-2 py-1.5 font-semibold">{r.gini_coefficient}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        <div className="lg:col-span-6 rounded-xl border border-slate-200 bg-white p-4 shadow-xs space-y-3">
          <div>
            <h3 className="text-sm font-bold text-slate-900">Komparator Profil 2 sampai 4 Kecamatan (Skala Normalisasi 0-1)</h3>
            <p className="text-xs text-slate-600">Klik tombol kecamatan di bawah (2-4 pilihan); jarak faskes sudah dibalik agar 1.0 berarti paling dekat.</p>
          </div>
          <div className="flex flex-wrap gap-1.5 max-h-24 overflow-y-auto">
            {(ov?.kecamatan_rows || []).map((k) => {
              const active = selectedIds.includes(k.destination_id);
              return (
                <button
                  key={k.destination_id}
                  onClick={() => toggleId(k.destination_id)}
                  className={`rounded-full px-2.5 py-1 text-[11px] font-medium border ${
                    active
                      ? "border-teal-700 bg-teal-700 text-white"
                      : "border-slate-300 bg-white text-slate-700 hover:bg-slate-50"
                  }`}
                >
                  #{k.marcos_rank} {k.kecamatan}
                </button>
              );
            })}
          </div>
          {compareQ.data && (
            <RadarCompareChart data={compareQ.data.radar_series} destinations={compareQ.data.destinations} />
          )}
        </div>
      </div>

      {ov && (
        <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
          <div className="lg:col-span-7 rounded-xl border border-slate-200 bg-white p-4 shadow-xs">
            <h3 className="text-sm font-bold text-slate-900 mb-2">Audit Kesenjangan Pemetaan Terbuka (Anomali VGI OSM)</h3>
            <p className="text-xs text-slate-600 mb-3">
              Kecamatan dengan aktivitas bisnis komersial zona cukup tinggi tetapi titik peta terbuka OpenStreetMap masih kosong atau minim (prioritas pemetaan partisipatif).
            </p>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="bg-slate-50 text-slate-600">
                  <tr>
                    <th className="px-2.5 py-2">Kecamatan</th>
                    <th className="px-2.5 py-2">Koridor</th>
                    <th className="px-2.5 py-2">OSM Poligon</th>
                    <th className="px-2.5 py-2">Lokasi Komersial Zona</th>
                    <th className="px-2.5 py-2">Flag Anomali</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {ov.osm_vgi_anomalies.map((a) => (
                    <tr key={a.destination_id}>
                      <td className="px-2.5 py-2 font-semibold">{a.kecamatan}</td>
                      <td className="px-2.5 py-2">{a.corridor_id}</td>
                      <td className="px-2.5 py-2">{a.osm_polygon_pois}</td>
                      <td className="px-2.5 py-2">{a.zone_google_poi_count}</td>
                      <td className="px-2.5 py-2">
                        <span className="rounded bg-purple-100 px-2 py-0.5 font-mono text-[11px] text-purple-900">
                          {a.osm_vgi_anomaly_flag}
                        </span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          <div className="lg:col-span-5 rounded-xl border border-slate-200 bg-white p-4 shadow-xs">
            <h3 className="text-sm font-bold text-slate-900 mb-2">Sebaran Kategori Usaha Dominan Zona</h3>
            <div className="h-52 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={ov.dominant_categories} layout="vertical">
                  <CartesianGrid strokeDasharray="3 3" />
                  <XAxis type="number" />
                  <YAxis dataKey="category" type="category" width={130} tick={{ fontSize: 11 }} />
                  <Tooltip />
                  <Bar dataKey="count" name="Jumlah Kecamatan" fill="#0d9488" />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
