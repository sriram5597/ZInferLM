const VARIANTS = {
  primary:
    "border-accent bg-accent text-white hover:border-accent-2 hover:bg-accent-2",
  secondary: "border-line bg-surface-2 text-foreground hover:bg-surface-3",
  danger: "border-danger/50 bg-danger/15 text-danger hover:bg-danger/25",
};

const SIZES = {
  sm: "h-8 rounded-lg px-3 text-xs",
  md: "h-10 rounded-xl px-4 text-sm",
};

// Shared button so variant styling is defined once instead of being
// copy-pasted as class strings across components.
export default function Button({
  variant = "secondary",
  size = "md",
  type = "button",
  className = "",
  ...props // React 19 passes `ref` through props straight onto the <button>.
}) {
  return (
    <button
      type={type}
      className={`focus-ring inline-flex shrink-0 items-center justify-center gap-1.5 border font-medium transition-colors disabled:cursor-not-allowed disabled:opacity-40 ${SIZES[size]} ${VARIANTS[variant]} ${className}`}
      {...props}
    />
  );
}
