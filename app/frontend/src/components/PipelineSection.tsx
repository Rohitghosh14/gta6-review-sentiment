import {
  ClassifyStepDiagram,
  CleanStepDiagram,
  VectorStepDiagram,
} from './PipelineDiagrams';

const STEPS = [
  {
    num: '01',
    title: 'Clean the text',
    body: 'Strip URLs with clean_text and map 0-10 scores to negative (0-3), mixed (4-6), and positive (7-10).',
    Diagram: CleanStepDiagram,
  },
  {
    num: '02',
    title: 'Turn words into features',
    body: 'Build 1-2 word n-grams plus platform flags, or 128-token WordPiece sequences for DistilBERT.',
    Diagram: VectorStepDiagram,
  },
  {
    num: '03',
    title: 'Classify with balanced weights',
    body: 'Weight classes inversely so the 10% mixed tier is not overwhelmed by extreme 0 and 10 scores.',
    Diagram: ClassifyStepDiagram,
  },
] as const;

/** Three-step methodology walkthrough with bespoke inline diagrams. */
export function PipelineSection() {
  return (
    <section id="how-it-works" className="tool-section reveal-section" aria-labelledby="pipeline-heading">
      <div className="container">
        <div className="section-header">
          <h2 id="pipeline-heading" className="section-title">
            How it works
          </h2>
          <p className="section-note">
            Reviewer-grouped splits keep cross-platform posts isolated.
          </p>
        </div>

        <ol className="steps-list">
          {STEPS.map(({ num, title, body, Diagram }) => (
            <li className="step-row" key={num}>
              <span className="step-num">{num}</span>
              <div className="step-copy">
                <h3 className="step-title">{title}</h3>
                <p className="step-body">{body}</p>
              </div>
              <div className="step-visual">
                <Diagram />
              </div>
            </li>
          ))}
        </ol>
      </div>
    </section>
  );
}
