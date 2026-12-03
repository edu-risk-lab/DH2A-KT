# Cover letter — Expert Systems (Wiley)

**Manuscript:** What Earns the Gain? Controlled Attribution and Decision Reliability for Auxiliary Knowledge in Knowledge Tracing

**Running title:** What earns a knowledge-tracing gain?

**Article type:** Original article

**Corresponding author:** Le Hoang Son, VNU Information Technology Institute, Vietnam National University, Hanoi; sonlh@vnu.edu.vn; ORCID 0000-0001-6356-0046

**Author email addresses:** Tuan Dao Minh, tuanymc@utehy.edu.vn; Khanh-Trinh Nguyen, trinhnk@utehy.edu.vn; Duong Nguyen Tien, duongnt@utehy.edu.vn; Quoc Khanh Ngo, quockhanhngo.official@gmail.com; Van-Hau Nguyen, nvhau66@gmail.com; Le Hoang Son, sonlh@vnu.edu.vn.

Dear Editors,

Knowledge tracing systems are extended with auxiliary knowledge, such as response timing or concept structure, and the extension is usually validated by one AUC, often from a single training run. Our manuscript asks how much of such a gain remains under controls that keep the added branch, how sensitive credit decisions are to the decision rule, and whether outcome-based tests and availability checks accept inputs that would not be available when a prediction is made.

We retrain each component against controls that keep its added capacity while removing its content, on three public corpora, two encoders, three learner splits, and ten paired seeds, and decide credit with a one-sided test against a smallest effect of interest with family-wise adjustment. Three findings follow:

- For an elapsed-time input on XES3G5M, a descriptive decomposition along one fixed order of control arms (one learner fold) assigns about 38% (95% interval 33–43%) of the gain to elapsed-time content and the rest to the added branch and to adding a zero-gap indicator (zero gaps occur on 58% of rows, not only at attempt boundaries). With one record per attempt, the content step is about 27%. These are not causal shares.
- Across 29 primary contrasts, a single run with the same threshold would credit about 13 and the controlled test 3, all of them the time package with the recurrent tracer on XES3G5M and none an input on its own. This measures how much credit depends on the rule, not how many single-run credits are wrong.
- On Junyi, gaps between completion timestamps contain the duration of the scored response. Outcome-based tests credit them; only an availability check rejects them.

The paper fits Expert Systems as a validation method for knowledge-engineered tutoring components: it states which control, record structure, and input availability a reported gain rests on before the component is deployed. It does not propose a new tracer. The credit labels are a retrospective reanalysis of collected runs under a rule fixed after an earlier analysis was known; the manuscript states this history and reports every label that changes.

The main text is about 9,000 words including abstract, tables, captions, and references, under the 15,000-word limit. Appendices are provided as a separate Supporting Information file.

**Prior submission.** An earlier version was submitted to Knowledge-Based Systems and was rejected. The present version is restructured around three research questions and adds the decomposition and rule-comparison analyses.

**Related manuscript.** A companion manuscript by the same authors on train-only graph construction and pairwise leakage diagnostics is in preparation for submission to the Journal of Educational Data Mining. This submission reuses its public construction code (commit `5e3d6a0`) and does not depend on reading that manuscript.

**Declarations.** The work has not been published and is not under consideration elsewhere. All authors approve this submission. This research received no specific grant. The authors declare no competing interests. Code and numeric artefacts are at https://github.com/edu-risk-lab/DH2A-KT (code and results tag `es-submit-2026-12-03`, DOI 10.5281/zenodo.24757878).

Sincerely,

Le Hoang Son
Corresponding author
sonlh@vnu.edu.vn
