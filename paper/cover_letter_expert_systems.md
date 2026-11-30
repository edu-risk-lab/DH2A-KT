# Cover letter — Expert Systems (Wiley)

**Manuscript:** Validating Auxiliary Knowledge in Knowledge Tracing: A Credit Protocol with Controls, Availability Checks, and Family-Wise Decisions

**Running title:** Credit with controls and availability.

**Article type:** Original article

**Journal:** Expert Systems (Wiley)

**Corresponding author:** Le Hoang Son, VNU Information Technology Institute, Vietnam National University, Hanoi; sonlh@vnu.edu.vn; ORCID 0000-0001-6356-0046

**Author email addresses:** Tuan Dao Minh, tuanymc@utehy.edu.vn; Khanh-Trinh Nguyen, trinhnk@utehy.edu.vn; Duong Nguyen Tien, duongnt@utehy.edu.vn; Quoc Khanh Ngo, quockhanhngo.official@gmail.com; Van-Hau Nguyen, nvhau66@gmail.com; Le Hoang Son, sonlh@vnu.edu.vn.

Dear Editors,

We submit a knowledge-validation paper for knowledge tracing. Knowledge tracing systems are often built by adding auxiliary knowledge (question–concept incidence, concept graphs, response timing) to a sequence model and are judged by one AUC for the whole system. The manuscript proposes a credit protocol that decides which piece of knowledge earned a gain.

The protocol builds auxiliary knowledge from training learners only, audits membership leakage and input availability, compares each message with a designated control, and assigns one of three outcomes from ten paired seeds on pooled held-out evaluation AUC: credited; positive, not credited; or unsupported. The families, primary metric, and decision rule were fixed in the repository for a retrospective reanalysis of already-collected ten-seed runs. The paper does not propose a new state-of-the-art tracer.

The paper fits Expert Systems as a knowledge-engineering method: it decides which injected auxiliary knowledge may be credited, against a designated control and an availability boundary, rather than ranking tracers by one AUC. The review PDF is a 12-point single-column compile. Appendices are a separate Supporting Information file. An exploratory rating of model-generated explanations is in the repository and is not part of the submitted files.

We apply the protocol to one elapsed-time message on three corpora, two encoders, and three learner folds. In the primary family, only the time package on XES3G5M with a recurrent tracer is credited, and only as a package on KC-expanded rows; the aligned gap is not credited, and with one row per attempt the package is positive and not credited. No primary ASSISTments or attention-encoder contrast is credited. Junyi gaps unavailable at attempt onset are diagnostics, not credit. A leaked hint would be labelled credited under earlier interval/seed rules and is flagged only by a provenance audit. The manuscript states the rule history and reports every contrast whose label changes.

**Prior submission.** This manuscript was submitted to Knowledge-Based Systems and was rejected. The present version is rewritten as a protocol paper: the credit rule, the three outcomes, and the procedure for registering a new message are stated before the tracer. We do not attach the KBS reviews.

**Related manuscript.** A companion manuscript by the same authors is being transferred to the Journal of Educational Data Mining. It audits pairwise train-only graphs. Shared material is the public train-only graph-construction pipeline pinned in the Data Availability Statement (GitHub commit `5e3d6a0`). This submission adds the credit protocol, availability gate, and family-wise decisions. Credit outcomes do not depend on reading that unpublished PDF; we do not attach it.

**Declarations.** The work has not been published and is not under consideration elsewhere. All authors approve this submission. This research did not receive any specific grant from funding agencies in the public, commercial, or not-for-profit sectors. The authors have no competing interests to declare. Code and numeric artefacts are at https://github.com/edu-risk-lab/DH2A-KT. The submission tag `es-submit-2026-11-24` will be created at deposit; archival DOIs for earlier manuscript states are listed in the Data Availability Statement.

Thank you for your consideration.

Sincerely,

Le Hoang Son  
Corresponding author  
sonlh@vnu.edu.vn
