import { useEffect, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer } from "recharts";
import { Play, Save, Trash2, RotateCcw, Lock } from "lucide-react";
import { api } from "../api/client";

interface Props {
  initialDestId: string;
  publicDemoMode?: boolean;
}

export function McdmSimulatorPage({ initialDestId, publicDemoMode = false }: Props) {
  const qc = useQueryClient();
  const [alpha, setAlpha] = useState(0.5);
  const [simDestId, setSimDestId] = useState(initialDestId || "KEC_CIBINGBIN");
  const [nearestHealthKm, setNearestHealthKm] = useState("5.0");
  const [accommodation3km, setAccommodation3km] = useState("5");
  const [transport3km, setTransport3km] = useState("2");
  const [poiCount3km, setPoiCount3km] = useState("");
  const [scenarioName, setScenarioName] = useState("Intervensi Faskes & Homestay Cibingbin");

  useEffect(() => {
    if (initialDestId) setSimDestId(initialDestId);
  }, [initialDestId]);

  const mcdmQ = useQuery({
    queryKey: ["mcdm-rankings", alpha],
    queryFn: () => api.getMcdmRankings(alpha),
  });
  const detailQ = useQuery({
    queryKey: ["gis-detail", simDestId],
    queryFn: () => api.getKecamatanDetail(simDestId),
    enabled: Boolean(simDestId),
  });
  const scenariosQ = useQuery({ queryKey: ["mcdm-scenarios"], queryFn: api.listScenarios });

  const simMut = useMutation({ mutationFn: api.simulateWhatIf });
  const saveMut = useMutation({
    mutationFn: api.createScenario,
    onSuccess: () => qc.invalidateQueries({ queryKey: ["mcdm-scenarios"] }),
  });
  const delMut = useMutation({
    mutationFn: api.deleteScenario,
    onSuccess: () => qc.invalidateQueries({ queryKey: ["mcdm-scenarios"] }),
  });

  const buildOverrides = () => {
    const criteria: Record<string, number> = {};
    if (nearestHealthKm.trim() !== "") criteria.nearest_health_km = Number(nearestHealthKm);
    if (accommodation3km.trim() !== "") criteria.accommodation_3km = Number(accommodation3km);
    if (transport3km.trim() !== "") criteria.transport_access_3km = Number(transport3km);
    if (poiCount3km.trim() !== "") criteria.poi_count_3km = Number(poiCount3km);
    return [{ destination_id: simDestId, criteria }];
  };

  const mcdm = mcdmQ.data;
  const weightChartData = mcdm
    ? mcdm.criteria.map((c) => ({
        name: c.name.replace("zone_google_", "zg_").replace("_3km", ""),
        CRITIC: Number((mcdm.weights.critic[c.name] * 100).toFixed(2)),
        MEREC: Number((mcdm.weights.merec[c.name] * 100).toFixed(2)),
        Gabungan: Number((mcdm.weights.combined[c.name] * 100).toFixed(2)),
      }))
    : [];

  const curProf = detailQ.data?.profile;

  return (
    <div className="space-y-5">
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        <div className="lg:col-span-6 rounded-xl border border-slate-200 bg-white p-4 shadow-xs space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="text-sm font-bold text-slate-900">Bobot Objektif CRITIC-MEREC</h3>
              <p className="text-xs text-slate-600">Geser slider alpha untuk menyeimbangkan CRITIC (kontras/konflik) dan MEREC (penghapusan logaritmik).</p>
            </div>
            <div className="flex items-center gap-2">
              <span className="text-xs font-bold text-teal-800">alpha = {alpha.toFixed(2)}</span>
              <button
                onClick={() => setAlpha(0.5)}
                className="inline-flex items-center gap-1 rounded border border-slate-300 px-2 py-1 text-[11px] hover:bg-slate-50"
              >
                <RotateCcw className="h-3 w-3" /> Reset 0.5
              </button>
            </div>
          </div>
          <input
            type="range"
            min={0}
            max={1}
            step={0.05}
            value={alpha}
            onChange={(e) => setAlpha(Number(e.target.value))}
            className="w-full accent-teal-700"
          />
          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={weightChartData}>
                <CartesianGrid strokeDasharray="3 3" />
                <XAxis dataKey="name" tick={{ fontSize: 10 }} angle={-18} textAnchor="end" height={55} />
                <YAxis unit="%" tick={{ fontSize: 11 }} />
                <Tooltip />
                <Legend />
                <Bar dataKey="CRITIC" fill="#94a3b8" />
                <Bar dataKey="MEREC" fill="#3b82f6" />
                <Bar dataKey="Gabungan" fill="#0f766e" />
              </BarChart>
            </ResponsiveContainer>
          </div>
          {mcdm?.robustness?.inter_method_agreement && (
            <div className="grid grid-cols-3 gap-2 rounded-lg bg-slate-50 p-2.5 text-center text-xs border border-slate-100">
              <div>
                <div className="text-slate-500">Spearman MARCOS-TOPSIS</div>
                <div className="font-bold">{mcdm.robustness.inter_method_agreement.spearman_marcos_topsis}</div>
              </div>
              <div>
                <div className="text-slate-500">Spearman MARCOS-MABAC</div>
                <div className="font-bold">{mcdm.robustness.inter_method_agreement.spearman_marcos_mabac}</div>
              </div>
              <div>
                <div className="text-slate-500">Rank Reversal MARCOS</div>
                <div className="font-bold text-emerald-700">
                  {mcdm.robustness.rank_reversal?.marcos?.pairwise_reversals ?? 0} pembalikan
                </div>
              </div>
            </div>
          )}
        </div>

        <div className="lg:col-span-6 rounded-xl border border-slate-200 bg-white p-4 shadow-xs space-y-3">
          <div>
            <h3 className="text-sm font-bold text-slate-900">Simulator "What-If" Kebijakan Pembangunan (In-Memory)</h3>
            <p className="text-xs text-slate-600">
              Uji dampak pembangunan faskes, homestay, atau halte terhadap peringkat kecamatan tanpa mengubah data riset dasar.
            </p>
          </div>

          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 text-xs">
            <label className="block font-medium text-slate-700">
              Kecamatan Target:
              <select
                value={simDestId}
                onChange={(e) => setSimDestId(e.target.value)}
                className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-2.5 py-2 text-xs"
              >
                {(mcdm?.rankings || []).map((r) => (
                  <option key={r.destination_id} value={r.destination_id}>
                    #{r.marcos_rank} {r.kecamatan} ({r.corridor_id})
                  </option>
                ))}
              </select>
            </label>
            <div className="rounded-lg bg-slate-50 border border-slate-200 p-2">
              <div className="text-[11px] text-slate-500">Kondisi Aktual Saat Ini</div>
              {curProf ? (
                <div className="mt-0.5 text-slate-700">
                  Rank <strong>#{curProf.marcos_rank}</strong> | Faskes: <strong>{curProf.nearest_health_km} km</strong> | Akom: <strong>{curProf.accommodation_3km}</strong> | Trans: <strong>{curProf.transport_access_3km}</strong>
                </div>
              ) : (
                <div>Memuat...</div>
              )}
            </div>
            <label className="block font-medium text-slate-700">
              Target Jarak Faskes Terdekat (km):
              <input
                type="number"
                step="0.5"
                min="0.1"
                value={nearestHealthKm}
                onChange={(e) => setNearestHealthKm(e.target.value)}
                className="mt-1 w-full rounded-lg border border-slate-300 px-2.5 py-1.5"
              />
            </label>
            <label className="block font-medium text-slate-700">
              Target Akomodasi OSM (3 km):
              <input
                type="number"
                min="0"
                value={accommodation3km}
                onChange={(e) => setAccommodation3km(e.target.value)}
                className="mt-1 w-full rounded-lg border border-slate-300 px-2.5 py-1.5"
              />
            </label>
            <label className="block font-medium text-slate-700">
              Target Akses Transportasi (3 km):
              <input
                type="number"
                min="0"
                value={transport3km}
                onChange={(e) => setTransport3km(e.target.value)}
                className="mt-1 w-full rounded-lg border border-slate-300 px-2.5 py-1.5"
              />
            </label>
            <label className="block font-medium text-slate-700">
              Target Total POI OSM 3 km (opsional):
              <input
                type="number"
                min="0"
                placeholder="Kosongkan jika tetap"
                value={poiCount3km}
                onChange={(e) => setPoiCount3km(e.target.value)}
                className="mt-1 w-full rounded-lg border border-slate-300 px-2.5 py-1.5"
              />
            </label>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <button
              onClick={() => simMut.mutate({ alpha, overrides: buildOverrides() })}
              disabled={simMut.isPending}
              className="inline-flex items-center gap-1.5 rounded-lg bg-teal-700 px-3.5 py-2 text-xs font-semibold text-white hover:bg-teal-800 disabled:opacity-50"
            >
              <Play className="h-3.5 w-3.5" />
              Hitung Ulang Simulasi
            </button>
            {!publicDemoMode ? (
              <>
                <input
                  type="text"
                  value={scenarioName}
                  onChange={(e) => setScenarioName(e.target.value)}
                  className="flex-1 min-w-44 rounded-lg border border-slate-300 px-2.5 py-2 text-xs"
                  placeholder="Nama skenario rapat..."
                />
                <button
                  onClick={() => {
                    if (!scenarioName.trim()) return;
                    saveMut.mutate({
                      name: scenarioName.trim(),
                      description: `Simulasi What-If pada ${simDestId} (alpha=${alpha})`,
                      alpha,
                      overrides: buildOverrides(),
                    });
                  }}
                  disabled={saveMut.isPending}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs font-semibold text-slate-800 hover:bg-slate-50"
                >
                  <Save className="h-3.5 w-3.5" />
                  Simpan Skenario
                </button>
              </>
            ) : (
              <span className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1.5 text-[11px] text-slate-600">
                <Lock className="h-3 w-3 text-slate-500" />
                Simulasi berjalan in-memory; penyimpanan skenario ke database terkunci untuk admin.
              </span>
            )}
          </div>

          {simMut.data && simMut.data.changed_destinations.length > 0 && (
            <div className="rounded-xl border border-emerald-200 bg-emerald-50 p-3 text-xs space-y-1.5">
              {simMut.data.changed_destinations.map((cd) => (
                <div key={cd.destination_id} className="space-y-1">
                  <div className="font-bold text-emerald-950">Hasil Simulasi: Kecamatan {cd.kecamatan}</div>
                  <div className="grid grid-cols-3 gap-2">
                    <div>
                      MARCOS: <strong>#{cd.baseline.marcos_rank} -&gt; #{cd.simulated.marcos_rank}</strong>{" "}
                      <span className="text-emerald-800 font-semibold">(+{cd.delta.marcos_rank_change} peringkat, skor {cd.delta.marcos_score_change >= 0 ? "+" : ""}{cd.delta.marcos_score_change})</span>
                    </div>
                    <div>TOPSIS: <strong>#{cd.baseline.topsis_rank} -&gt; #{cd.simulated.topsis_rank}</strong></div>
                    <div>MABAC: <strong>#{cd.baseline.mabac_rank} -&gt; #{cd.simulated.mabac_rank}</strong></div>
                  </div>
                </div>
              ))}
            </div>
          )}

          {scenariosQ.data && scenariosQ.data.scenarios.length > 0 && (
            <div className="border-t border-slate-100 pt-2 space-y-1.5">
              <div className="text-xs font-bold text-slate-700">Skenario Tersimpan di SQLite</div>
              <div className="space-y-1.5 max-h-36 overflow-y-auto">
                {scenariosQ.data.scenarios.map((sc) => (
                  <div key={sc.scenario_id} className="flex items-center justify-between rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1.5 text-xs">
                    <div>
                      <div className="font-semibold text-slate-900">{sc.name}</div>
                      <div className="text-[11px] text-slate-600">{sc.description}</div>
                    </div>
                    {!publicDemoMode && (
                      <button
                        onClick={() => delMut.mutate(sc.scenario_id)}
                        className="rounded p-1 text-rose-600 hover:bg-rose-50"
                        title="Hapus skenario"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    )}
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      </div>

      <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs">
        <h3 className="text-sm font-bold text-slate-900 mb-3">
          Matriks Peringkat Lengkap 32 Kecamatan (MARCOS, TOPSIS, MABAC pada alpha={alpha.toFixed(2)})
        </h3>
        <div className="overflow-x-auto max-h-96">
          <table className="w-full text-left text-xs">
            <thead className="sticky top-0 bg-slate-50 text-slate-700 border-b border-slate-200">
              <tr>
                <th className="px-2.5 py-2">Rank MARCOS</th>
                <th className="px-2.5 py-2">Kecamatan</th>
                <th className="px-2.5 py-2">Koridor</th>
                <th className="px-2.5 py-2">Skor MARCOS</th>
                <th className="px-2.5 py-2">Rank TOPSIS</th>
                <th className="px-2.5 py-2">Skor TOPSIS</th>
                <th className="px-2.5 py-2">Rank MABAC</th>
                <th className="px-2.5 py-2">Skor MABAC</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {(simMut.data?.rankings || mcdm?.rankings || []).map((r) => (
                <tr key={r.destination_id} className={r.destination_id === simDestId ? "bg-teal-50/70" : ""}>
                  <td className="px-2.5 py-1.5 font-bold">#{r.marcos_rank}</td>
                  <td className="px-2.5 py-1.5 font-semibold">{r.kecamatan}</td>
                  <td className="px-2.5 py-1.5">{r.corridor_id}</td>
                  <td className="px-2.5 py-1.5 font-mono">{r.marcos_score.toFixed(6)}</td>
                  <td className="px-2.5 py-1.5">#{r.topsis_rank}</td>
                  <td className="px-2.5 py-1.5 font-mono">{r.topsis_score.toFixed(6)}</td>
                  <td className="px-2.5 py-1.5">#{r.mabac_rank}</td>
                  <td className="px-2.5 py-1.5 font-mono">{r.mabac_score.toFixed(6)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
