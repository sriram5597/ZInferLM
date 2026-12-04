// Shared form-control styling so every input looks and focuses the same.

export const INPUT =
  "w-full rounded-lg border border-line bg-surface-2 px-3 py-2 text-sm text-foreground outline-none transition-[border-color,box-shadow] placeholder:text-muted focus:border-accent focus:ring-2 focus:ring-accent/25";

export const TEXTAREA =
  "w-full resize-none rounded-xl border border-line bg-surface-2 px-3.5 py-2.5 text-sm leading-6 text-foreground outline-none transition-[border-color,box-shadow] placeholder:text-muted focus:border-accent focus:ring-2 focus:ring-accent/25";

export function NumberField({
  label,
  value,
  onChange,
  min,
  max,
  step,
  placeholder,
}) {
  return (
    <label className="flex flex-col gap-1.5 text-xs font-medium text-muted">
      {label}
      <input
        type="number"
        value={value}
        min={min}
        max={max}
        step={step}
        placeholder={placeholder}
        onChange={(event) => onChange(event.target.value)}
        className={INPUT}
      />
    </label>
  );
}
