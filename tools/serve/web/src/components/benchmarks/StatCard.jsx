export default function StatCard({ label, value, detail, tone = "default" }) {
  const valueTone =
    tone === "positive"
      ? "text-success"
      : tone === "accent"
        ? "text-accent"
        : "text-foreground";

  return (
    <div className="min-w-0 rounded-2xl border border-line bg-surface p-4">
      <p className="text-[11px] font-medium uppercase tracking-[0.08em] text-muted">
        {label}
      </p>
      <p
        className={`mt-1.5 truncate text-xl font-semibold tabular-nums sm:text-2xl ${valueTone}`}
        title={typeof value === "string" ? value : undefined}
      >
        {value}
      </p>
      {detail ? (
        <p className="mt-1 text-[11px] leading-4 text-muted">{detail}</p>
      ) : null}
    </div>
  );
}
