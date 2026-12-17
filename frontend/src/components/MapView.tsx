import { useEffect, useRef } from "react";
import L from "leaflet";
import type { KecamatanProfile } from "../api/types";

export type ChoroplethMetric =
  | "marcos_score"
  | "corridor_id"
  | "nearest_health_km"
  | "poi_count_3km"
  | "zone_google_total_reviews";

interface Props {
  kecamatanGeoJson: GeoJSON.FeatureCollection | undefined;
  osmPoisGeoJson: GeoJSON.FeatureCollection | undefined;
  metric: ChoroplethMetric;
  showOsmLayer: boolean;
  showHazardOverlay: boolean;
  selectedId: string | null;
  onSelectKecamatan: (id: string) => void;
}

const BUCKET_COLORS: Record<string, string> = {
  tourism_cluster: "#0d9488",
  accommodation: "#2563eb",
  fnb: "#d97706",
  transport_access: "#7c3aed",
  health_safety: "#dc2626",
  other: "#64748b",
};

function getPolygonColor(props: Partial<KecamatanProfile>, metric: ChoroplethMetric): string {
  if (metric === "corridor_id") {
    if (props.corridor_id === "C1") return "#15803d";
    if (props.corridor_id === "C2") return "#0284c7";
    return "#d97706";
  }
  if (metric === "nearest_health_km") {
    const v = Number(props.nearest_health_km ?? 99);
    if (v <= 2) return "#15803d";
    if (v <= 5) return "#65a30d";
    if (v <= 10) return "#f59e0b";
    if (v <= 15) return "#ea580c";
    return "#b91c1c";
  }
  if (metric === "poi_count_3km") {
    const v = Number(props.poi_count_3km ?? 0);
    if (v >= 40) return "#0f766e";
    if (v >= 15) return "#14b8a6";
    if (v >= 6) return "#5eead4";
    if (v >= 2) return "#fde68a";
    return "#fca5a5";
  }
  if (metric === "zone_google_total_reviews") {
    const v = Number(props.zone_google_total_reviews ?? 0);
    if (v >= 30000) return "#14532d";
    if (v >= 10000) return "#16a34a";
    if (v >= 3000) return "#84cc16";
    if (v >= 1000) return "#facc15";
    return "#f87171";
  }
  const s = Number(props.marcos_score ?? 0);
  if (s >= 0.55) return "#15803d";
  if (s >= 0.40) return "#65a30d";
  if (s >= 0.30) return "#eab308";
  if (s >= 0.24) return "#f97316";
  return "#dc2626";
}

export function MapView({
  kecamatanGeoJson,
  osmPoisGeoJson,
  metric,
  showOsmLayer,
  showHazardOverlay,
  selectedId,
  onSelectKecamatan,
}: Props) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const mapRef = useRef<L.Map | null>(null);
  const polygonLayerRef = useRef<L.GeoJSON | null>(null);
  const poiLayerRef = useRef<L.LayerGroup | null>(null);
  const badgeLayerRef = useRef<L.LayerGroup | null>(null);

  useEffect(() => {
    if (!containerRef.current || mapRef.current) return;
    const map = L.map(containerRef.current, {
      center: [-6.98, 108.56],
      zoom: 11,
      minZoom: 10,
      maxZoom: 17,
    });
    L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
      attribution: "(c) OpenStreetMap contributors (ODbL 1.0) | Batas: HDX-BPS-2020 (CC-BY-IGO)",
    }).addTo(map);
    mapRef.current = map;

    return () => {
      map.remove();
      mapRef.current = null;
    };
  }, []);

  useEffect(() => {
    const map = mapRef.current;
    if (!map || !kecamatanGeoJson) return;

    if (polygonLayerRef.current) {
      polygonLayerRef.current.remove();
    }
    if (badgeLayerRef.current) {
      badgeLayerRef.current.remove();
    }

    const geoLayer = L.geoJSON(kecamatanGeoJson, {
      style: (feature) => {
        const props = (feature?.properties || {}) as Partial<KecamatanProfile>;
        const isSelected = props.destination_id === selectedId;
        return {
          fillColor: getPolygonColor(props, metric),
          fillOpacity: isSelected ? 0.85 : 0.65,
          color: isSelected ? "#0f172a" : "#ffffff",
          weight: isSelected ? 3 : 1.2,
          dashArray: showHazardOverlay && props.is_landslide_art32 ? "4 3" : undefined,
        };
      },
      onEachFeature: (feature, layer) => {
        const props = (feature.properties || {}) as Partial<KecamatanProfile>;
        layer.bindTooltip(
          `<div class="text-xs"><strong>${props.kecamatan || ""}</strong> (${props.corridor_id || ""})<br/>MARCOS #${props.marcos_rank ?? "-"} (${Number(props.marcos_score ?? 0).toFixed(4)})<br/>Faskes terdekat: ${props.nearest_health_km ?? "-"} km</div>`,
          { sticky: true }
        );
        layer.on("click", () => {
          if (props.destination_id) {
            onSelectKecamatan(props.destination_id);
          }
        });
      },
    }).addTo(map);
    polygonLayerRef.current = geoLayer;

    if (showHazardOverlay) {
      const grp = L.layerGroup().addTo(map);
      for (const feat of kecamatanGeoJson.features) {
        const p = (feat.properties || {}) as Partial<KecamatanProfile>;
        if (!p.latitude || !p.longitude) continue;
        const badges: string[] = [];
        if (p.is_tngc_art31) badges.push("TNGC");
        if (p.is_landslide_art32) badges.push("Longsor");
        if (p.is_geothermal_ksk) badges.push("PanasBumi");
        if (badges.length === 0) continue;
        L.marker([p.latitude, p.longitude], {
          interactive: false,
          icon: L.divIcon({
            className: "irtdss-zone-badge",
            html: `<div style="background:rgba(15,23,42,0.82);color:#fff;font-size:10px;padding:1px 5px;border-radius:4px;white-space:nowrap;border:1px solid rgba(255,255,255,0.4);">${badges.join(" | ")}</div>`,
          }),
        }).addTo(grp);
      }
      badgeLayerRef.current = grp;
    }
  }, [kecamatanGeoJson, metric, showHazardOverlay, selectedId, onSelectKecamatan]);

  useEffect(() => {
    const map = mapRef.current;
    if (!map) return;
    if (poiLayerRef.current) {
      poiLayerRef.current.remove();
      poiLayerRef.current = null;
    }
    if (!showOsmLayer || !osmPoisGeoJson) return;

    const grp = L.layerGroup().addTo(map);
    for (const feat of osmPoisGeoJson.features) {
      if (feat.geometry?.type !== "Point") continue;
      const [lon, lat] = feat.geometry.coordinates;
      const p = (feat.properties || {}) as Record<string, string>;
      const bucket = p.support_bucket || "other";
      const color = BUCKET_COLORS[bucket] || BUCKET_COLORS.other;
      L.circleMarker([lat, lon], {
        radius: 5,
        fillColor: color,
        color: "#ffffff",
        weight: 1,
        opacity: 0.9,
        fillOpacity: 0.85,
      })
        .bindPopup(
          `<div class="text-xs"><strong>${p.name || "(Tanpa Nama OSM)"}</strong><br/>Kategori: ${p.category || "-"} / ${p.subcategory || "-"}<br/>Klaster: ${bucket}<br/>Kecamatan: ${p.kecamatan || "-"}<br/><em>${p.attribution || "(c) OpenStreetMap contributors (ODbL 1.0)"}</em></div>`
        )
        .addTo(grp);
    }
    poiLayerRef.current = grp;
  }, [osmPoisGeoJson, showOsmLayer]);

  return (
    <div className="relative h-full w-full">
      <div ref={containerRef} className="h-full w-full rounded-xl border border-slate-200" />
      <div className="mt-1.5 flex flex-wrap items-center justify-between gap-2 text-[11px] text-slate-600">
        <span>Sumber Peta Terbuka: (c) OpenStreetMap contributors (ODbL 1.0) & HDX-BPS-2020 (CC-BY-IGO)</span>
        <span>0 data pin/ulasan individual Google Maps ditampilkan (ToS Section 3.2.3 Compliant)</span>
      </div>
    </div>
  );
}
