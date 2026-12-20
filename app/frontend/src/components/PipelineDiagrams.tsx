/* Custom geometric schematic diagrams for the 3-step pipeline section */

export function CleanStepDiagram() {
  return (
    <svg
      className="step-diagram"
      width="240"
      height="56"
      viewBox="0 0 240 56"
      fill="none"
      aria-hidden="true"
    >
      <rect x="1" y="8" width="96" height="40" rx="4" stroke="currentColor" strokeOpacity="0.45" />
      <line x1="12" y1="22" x2="68" y2="22" stroke="currentColor" strokeWidth="2" strokeOpacity="0.7" />
      <line x1="12" y1="34" x2="86" y2="34" stroke="currentColor" strokeWidth="2" strokeOpacity="0.35" strokeDasharray="3 3" />
      <path d="M106 28 H132 M127 23 L133 28 L127 33" stroke="currentColor" strokeWidth="1.75" />
      <rect x="142" y="8" width="96" height="40" rx="4" stroke="currentColor" strokeOpacity="0.85" />
      <line x1="154" y1="22" x2="218" y2="22" stroke="currentColor" strokeWidth="2" />
      <line x1="154" y1="34" x2="196" y2="34" stroke="currentColor" strokeWidth="2" strokeOpacity="0.75" />
    </svg>
  );
}

export function VectorStepDiagram() {
  return (
    <svg
      className="step-diagram"
      width="240"
      height="56"
      viewBox="0 0 240 56"
      fill="none"
      aria-hidden="true"
    >
      <rect x="1" y="14" width="44" height="28" rx="3" stroke="currentColor" strokeOpacity="0.65" />
      <rect x="52" y="14" width="44" height="28" rx="3" stroke="currentColor" strokeOpacity="0.65" />
      <path d="M104 28 H128 M123 23 L129 28 L123 33" stroke="currentColor" strokeWidth="1.75" />
      <line x1="142" y1="44" x2="232" y2="44" stroke="currentColor" strokeOpacity="0.45" />
      <rect x="148" y="26" width="12" height="18" fill="currentColor" fillOpacity="0.55" />
      <rect x="166" y="14" width="12" height="30" fill="currentColor" fillOpacity="0.9" />
      <rect x="184" y="30" width="12" height="14" fill="currentColor" fillOpacity="0.45" />
      <rect x="202" y="18" width="12" height="26" fill="currentColor" fillOpacity="0.75" />
    </svg>
  );
}

export function ClassifyStepDiagram() {
  return (
    <svg
      className="step-diagram"
      width="240"
      height="56"
      viewBox="0 0 240 56"
      fill="none"
      aria-hidden="true"
    >
      <circle cx="24" cy="14" r="4" stroke="currentColor" strokeWidth="1.75" />
      <circle cx="24" cy="28" r="4" stroke="currentColor" strokeWidth="1.75" />
      <circle cx="24" cy="42" r="4" stroke="currentColor" strokeWidth="1.75" />
      <path d="M29 14 L82 28 M29 28 L82 28 M29 42 L82 28" stroke="currentColor" strokeOpacity="0.45" />
      <rect x="84" y="16" width="38" height="24" rx="4" stroke="currentColor" strokeOpacity="0.85" />
      <line x1="93" y1="28" x2="113" y2="28" stroke="currentColor" strokeWidth="2" />
      <path d="M128 28 H148" stroke="currentColor" strokeWidth="1.75" />
      <rect x="154" y="11" width="42" height="6" rx="3" fill="currentColor" fillOpacity="0.45" />
      <rect x="154" y="25" width="76" height="6" rx="3" fill="currentColor" fillOpacity="0.95" />
      <rect x="154" y="39" width="24" height="6" rx="3" fill="currentColor" fillOpacity="0.35" />
    </svg>
  );
}
