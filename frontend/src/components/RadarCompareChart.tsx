import {
  Radar,
  RadarChart,
  PolarGrid,
  PolarAngleAxis,
  PolarRadiusAxis,
  ResponsiveContainer,
  Legend,
  Tooltip,
} from "recharts";

const COLORS = ["#0f766e", "#2563eb", "#d97706", "#dc2626"];

interface Props {
  data: Array<Record<string, string | number>>;
  destinations: Array<{ destination_id: string; kecamatan: string }>;
}

export function RadarCompareChart({ data, destinations }: Props) {
  return (
    <div className="h-80 w-full">
      <ResponsiveContainer width="100%" height="100%">
        <RadarChart data={data}>
          <PolarGrid />
          <PolarAngleAxis dataKey="label" tick={{ fontSize: 11 }} />
          <PolarRadiusAxis domain={[0, 1]} tick={{ fontSize: 10 }} />
          {destinations.map((dest, idx) => (
            <Radar
              key={dest.destination_id}
              name={dest.kecamatan}
              dataKey={dest.destination_id}
              stroke={COLORS[idx % COLORS.length]}
              fill={COLORS[idx % COLORS.length]}
              fillOpacity={0.2}
            />
          ))}
          <Legend />
          <Tooltip />
        </RadarChart>
      </ResponsiveContainer>
    </div>
  );
}
