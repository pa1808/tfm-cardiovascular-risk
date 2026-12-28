import { useState } from "react";

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || "/api";

const fields = [
  {
    name: "age",
    label: "Age",
    unit: "years",
    type: "number",
    required: true,
    min: 0,
    max: 120,
    step: 1,
    placeholder: "e.g. 52",
  },
  {
    name: "male",
    label: "Sex",
    type: "select",
    required: true,
    options: [
      ["", "Select"],
      ["1", "Male"],
      ["0", "Female"],
    ],
  },
  {
    name: "education",
    label: "Education level",
    unit: "category",
    type: "select",
    options: [
      ["", "Not provided"],
      ["1", "Level 1"],
      ["2", "Level 2"],
      ["3", "Level 3"],
      ["4", "Level 4"],
    ],
    hint: "Dataset category (1–4)",
  },
  {
    name: "currentSmoker",
    label: "Currently smokes",
    type: "select",
    options: [
      ["", "Not provided"],
      ["1", "Yes"],
      ["0", "No"],
    ],
  },
  {
    name: "cigsPerDay",
    label: "Cigarettes per day",
    type: "number",
    min: 0,
    step: 1,
    placeholder: "e.g. 0",
  },
  {
    name: "BPMeds",
    label: "Blood pressure medication",
    type: "select",
    options: [
      ["", "Not provided"],
      ["1", "Yes"],
      ["0", "No"],
    ],
  },
  {
    name: "prevalentStroke",
    label: "History of stroke",
    type: "select",
    options: [
      ["", "Not provided"],
      ["1", "Yes"],
      ["0", "No"],
    ],
  },
  {
    name: "prevalentHyp",
    label: "Hypertension",
    type: "select",
    options: [
      ["", "Not provided"],
      ["1", "Yes"],
      ["0", "No"],
    ],
  },
  {
    name: "diabetes",
    label: "Diabetes",
    type: "select",
    options: [
      ["", "Not provided"],
      ["1", "Yes"],
      ["0", "No"],
    ],
  },
  {
    name: "totChol",
    label: "Total cholesterol",
    unit: "mg/dL",
    type: "number",
    min: 0,
    step: 0.1,
    placeholder: "e.g. 200",
  },
  {
    name: "sysBP",
    label: "Systolic blood pressure",
    unit: "mmHg",
    type: "number",
    min: 0,
    step: 0.1,
    placeholder: "e.g. 120",
  },
  {
    name: "diaBP",
    label: "Diastolic blood pressure",
    unit: "mmHg",
    type: "number",
    min: 0,
    step: 0.1,
    placeholder: "e.g. 80",
  },
  {
    name: "BMI",
    label: "Body mass index",
    unit: "kg/m²",
    type: "number",
    min: 0,
    step: 0.1,
    placeholder: "e.g. 24.5",
  },
  {
    name: "heartRate",
    label: "Heart rate",
    unit: "bpm",
    type: "number",
    min: 0,
    step: 1,
    placeholder: "e.g. 72",
  },
  {
    name: "glucose",
    label: "Glucose",
    unit: "mg/dL",
    type: "number",
    min: 0,
    step: 0.1,
    placeholder: "e.g. 90",
  },
];

const recommendations = {
  Low: {
    title: "Keep building healthy habits",
    text: "Your model-estimated risk is in the lower demo range. Continue routine preventive care and discuss your individual risk factors at regular checkups.",
    items: [
      "Stay active and choose a balanced eating pattern.",
      "Avoid tobacco and limit exposure to secondhand smoke.",
      "Keep up with routine blood pressure and cholesterol checks.",
    ],
  },
  Medium: {
    title: "Consider a conversation with your care team",
    text: "Your model-estimated risk is in the middle demo range. A healthcare professional can interpret this result alongside your history and other clinical information.",
    items: [
      "Schedule routine follow-up to review cardiovascular risk factors.",
      "Ask about monitoring blood pressure, cholesterol, and blood sugar.",
      "Discuss realistic activity, nutrition, and tobacco-cessation goals.",
    ],
  },
  High: {
    title: "Review this result with a healthcare professional",
    text: "Your model-estimated risk is in the higher demo range. This is not a diagnosis; please discuss your result and risk factors with a qualified healthcare professional.",
    items: [
      "Arrange a timely appointment to review your cardiovascular risk.",
      "Bring recent blood pressure and lab results, if available.",
      "Do not start, stop, or change medication based on this estimate.",
    ],
  },
};

function Icon({ name, size = 20 }) {
  const common = {
    width: size,
    height: size,
    viewBox: "0 0 24 24",
    fill: "none",
    stroke: "currentColor",
    strokeWidth: 1.8,
    strokeLinecap: "round",
    strokeLinejoin: "round",
    "aria-hidden": true,
  };

  if (name === "heart") {
    return (
      <svg {...common}>
        <path d="M20.8 8.7c0 5.2-8.8 10.1-8.8 10.1S3.2 13.9 3.2 8.7A4.7 4.7 0 0 1 12 6.3a4.7 4.7 0 0 1 8.8 2.4Z" />
        <path d="M5 12h3l1.5-3 2.3 6 1.7-3H19" />
      </svg>
    );
  }

  if (name === "shield") {
    return (
      <svg {...common}>
        <path d="M12 21s8-4 8-11V5l-8-3-8 3v5c0 7 8 11 8 11Z" />
        <path d="m9 12 2 2 4-4" />
      </svg>
    );
  }

  if (name === "arrow") {
    return (
      <svg {...common}>
        <path d="M5 12h14M13 6l6 6-6 6" />
      </svg>
    );
  }

  if (name === "check") {
    return (
      <svg {...common}>
        <path d="m5 12 4 4L19 6" />
      </svg>
    );
  }

  return null;
}

function makeInitialValues() {
  return Object.fromEntries(fields.map(({ name }) => [name, ""]));
}

function RiskGauge({ risk }) {
  const normalizedRisk = Math.max(0, Math.min(100, risk.risk_percentage));
  const circumference = Math.PI * 88;
  const offset = circumference * (1 - normalizedRisk / 100);
  const color =
    risk.risk_level === "Low"
      ? "var(--green)"
      : risk.risk_level === "Medium"
        ? "var(--yellow)"
        : "var(--red)";

  return (
    <div className="gauge-wrap" aria-label={`Estimated risk ${normalizedRisk.toFixed(1)} percent`}>
      <svg className="gauge" viewBox="0 0 220 132" role="img" aria-hidden="true">
        <path
          d="M 22 112 A 88 88 0 0 1 198 112"
          fill="none"
          stroke="#e9eeeb"
          strokeWidth="14"
          strokeLinecap="round"
        />
        <path
          d="M 22 112 A 88 88 0 0 1 198 112"
          fill="none"
          stroke={color}
          strokeWidth="14"
          strokeLinecap="round"
          strokeDasharray={circumference}
          strokeDashoffset={offset}
          className="gauge-progress"
        />
      </svg>
      <div className="gauge-reading">
        <strong>{normalizedRisk.toFixed(1)}<span>%</span></strong>
        <span>estimated risk</span>
      </div>
      <div className="gauge-scale" aria-hidden="true">
        <span>0%</span>
        <span>100%</span>
      </div>
    </div>
  );
}

function ResultCard({ risk }) {
  const guidance = recommendations[risk.risk_level];
  return (
    <section
      className={`result-card result-${risk.risk_level.toLowerCase()}`}
      aria-live="polite"
      aria-labelledby="result-title"
    >
      <div className="result-heading">
        <div>
          <div className="eyebrow">YOUR ESTIMATE</div>
          <h2 id="result-title">10-year risk overview</h2>
        </div>
        <span className="risk-pill">
          <span className="risk-dot" />
          {risk.risk_level} range
        </span>
      </div>

      <RiskGauge risk={risk} />

      <div className="result-divider" />

      <div className="recommendation-title">
        <span className="recommendation-icon">
          <Icon name="shield" size={18} />
        </span>
        <h3>{guidance.title}</h3>
      </div>
      <p className="recommendation-copy">{guidance.text}</p>
      <ul className="recommendation-list">
        {guidance.items.map((item) => (
          <li key={item}>
            <span className="list-check"><Icon name="check" size={14} /></span>
            {item}
          </li>
        ))}
      </ul>

      <p className="clinical-note">
        This educational estimate is not a diagnosis or a substitute for professional medical advice.
        Risk bands are illustrative and have not been clinically validated.
      </p>
    </section>
  );
}

export default function App() {
  const [values, setValues] = useState(makeInitialValues);
  const [risk, setRisk] = useState(null);
  const [error, setError] = useState("");
  const [isLoading, setIsLoading] = useState(false);

  function updateField(event) {
    const { name, value } = event.target;
    setValues((current) => ({ ...current, [name]: value }));
  }

  async function handleSubmit(event) {
    event.preventDefault();
    setError("");
    setRisk(null);
    setIsLoading(true);

    const payload = Object.fromEntries(
      Object.entries(values).map(([key, value]) => [
        key,
        value === "" ? null : Number(value),
      ]),
    );

    try {
      const response = await fetch(`${API_BASE_URL}/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });

      if (!response.ok) {
        const detail = await response.json().catch(() => null);
        const message = Array.isArray(detail?.detail)
          ? detail.detail.map((issue) => issue.msg).join(", ")
          : detail?.detail;
        throw new Error(message || `The risk service returned an error (${response.status}).`);
      }

      const result = await response.json();
      if (
        typeof result.risk_percentage !== "number" ||
        !["Low", "Medium", "High"].includes(result.risk_level)
      ) {
        throw new Error("The risk service returned an unexpected response.");
      }
      setRisk(result);
    } catch (requestError) {
      setError(
        requestError instanceof TypeError
          ? "Unable to connect to the risk service. Check that the FastAPI backend is running."
          : requestError.message,
      );
    } finally {
      setIsLoading(false);
    }
  }

  function handleReset() {
    setValues(makeInitialValues());
    setRisk(null);
    setError("");
  }

  return (
    <div className="app-shell">
      <header className="topbar">
        <a className="brand" href="#" aria-label="CardioSense home">
          <span className="brand-mark"><Icon name="heart" size={22} /></span>
          <span>cardio<span className="brand-light">sense</span></span>
        </a>
        <div className="topbar-note">
          <span className="secure-dot" />
          Private risk assessment
        </div>
      </header>

      <main>
        <section className="hero">
          <div className="hero-copy">
            <span className="hero-kicker">
              <span className="kicker-line" />
              PREVENTION STARTS WITH A CONVERSATION
            </span>
            <h1>Understand your heart health.<br /><em>One step at a time.</em></h1>
            <p>
              Enter your health details to see a model-based estimate of your 10-year
              cardiovascular risk and some helpful next steps.
            </p>
            <div className="hero-trust">
              <span className="trust-icon"><Icon name="shield" size={17} /></span>
              <span>Educational estimate · Not a diagnosis</span>
            </div>
          </div>
          <div className="hero-art" aria-hidden="true">
            <div className="art-glow" />
            <div className="art-ring art-ring-one" />
            <div className="art-ring art-ring-two" />
            <div className="art-heart"><Icon name="heart" size={74} /></div>
            <div className="art-orbit orbit-one" />
            <div className="art-orbit orbit-two" />
            <div className="art-chip chip-one"><span /> Heart health</div>
            <div className="art-chip chip-two">10 year outlook <strong>♡</strong></div>
          </div>
        </section>

        <section className="workspace" aria-label="Risk assessment">
          <div className="form-panel">
            <div className="panel-heading">
              <div>
                <span className="section-index">01 <span /> YOUR DETAILS</span>
                <h2>Tell us about your health</h2>
                <p>Use your most recent measurements where possible.</p>
              </div>
              <span className="required-note"><i /> Required</span>
            </div>

            <form onSubmit={handleSubmit}>
              <div className="field-grid">
                {fields.map((field) => (
                  <label className="field" key={field.name} htmlFor={field.name}>
                    <span className="field-label">
                      {field.label}
                      {field.required && <span className="required-star" aria-label="required">*</span>}
                      {field.unit && <span className="field-unit">{field.unit}</span>}
                    </span>
                    {field.type === "select" ? (
                      <select
                        id={field.name}
                        name={field.name}
                        value={values[field.name]}
                        onChange={updateField}
                        required={field.required}
                      >
                        {field.options.map(([value, label]) => (
                          <option key={value || "empty"} value={value}>{label}</option>
                        ))}
                      </select>
                    ) : (
                      <input
                        id={field.name}
                        name={field.name}
                        type="number"
                        value={values[field.name]}
                        onChange={updateField}
                        required={field.required}
                        min={field.min}
                        max={field.max}
                        step={field.step}
                        placeholder={field.placeholder}
                        inputMode="decimal"
                      />
                    )}
                    {field.hint && <span className="field-hint">{field.hint}</span>}
                  </label>
                ))}
              </div>

              <p className="form-footnote">
                Only age and sex are required. Leave unknown values blank and the model will handle them.
              </p>

              {error && (
                <div className="error-message" role="alert">
                  <span className="error-mark">!</span>
                  <span>{error}</span>
                </div>
              )}

              <div className="form-actions">
                <button className="submit-button" type="submit" disabled={isLoading}>
                  {isLoading ? (
                    <>
                      <span className="spinner" />
                      Calculating estimate
                    </>
                  ) : (
                    <>
                      Get my estimate
                      <Icon name="arrow" size={18} />
                    </>
                  )}
                </button>
                <button className="reset-button" type="button" onClick={handleReset} disabled={isLoading}>
                  Clear form
                </button>
              </div>
            </form>
          </div>

          <aside className="results-column">
            {risk ? (
              <ResultCard risk={risk} />
            ) : (
              <div className="empty-result">
                <div className="empty-icon"><Icon name="heart" size={30} /></div>
                <span className="section-index">02 <span /> YOUR RESULTS</span>
                <h2>Your estimate<br />will appear here.</h2>
                <p>Complete the form to get a personalized model estimate and practical guidance.</p>
                <div className="empty-divider" />
                <div className="range-guide">
                  <span className="range-heading">HOW TO READ YOUR RESULT</span>
                  <div><i className="legend-dot green" /><span>Low</span><small>Below 10%</small></div>
                  <div><i className="legend-dot yellow" /><span>Medium</span><small>10% to &lt;20%</small></div>
                  <div><i className="legend-dot red" /><span>High</span><small>20% or above</small></div>
                </div>
              </div>
            )}
          </aside>
        </section>

        <section className="disclaimer">
          <span className="disclaimer-icon"><Icon name="shield" size={18} /></span>
          <div>
            <strong>A helpful starting point, not the whole picture.</strong>
            <p>
              This tool provides an educational estimate based on a machine-learning model. It is not
              clinically validated, cannot diagnose or predict an individual outcome, and should not
              replace advice from a qualified healthcare professional.
            </p>
          </div>
        </section>
      </main>

      <footer className="footer">
        <a className="brand footer-brand" href="#" aria-label="CardioSense home">
          <span className="brand-mark"><Icon name="heart" size={19} /></span>
          <span>cardio<span className="brand-light">sense</span></span>
        </a>
        <span>Made for more informed health conversations.</span>
        <span className="footer-meta">Educational use only</span>
      </footer>
    </div>
  );
}
