import { ShieldCheck, ShieldAlert } from "lucide-react";

interface Props {
  status: string;
  compact?: boolean;
}

export function ComplianceBadge({ status, compact = false }: Props) {
  const isPass = status === "PASS";
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-1 text-xs font-semibold ${
        isPass
          ? "bg-emerald-50 text-emerald-800 border border-emerald-200"
          : "bg-red-50 text-red-800 border border-red-200"
      }`}
    >
      {isPass ? <ShieldCheck className="h-3.5 w-3.5" /> : <ShieldAlert className="h-3.5 w-3.5" />}
      {compact ? `ToS ${status}` : `Audit Kepatuhan Google ToS & OSM: ${status}`}
    </span>
  );
}
