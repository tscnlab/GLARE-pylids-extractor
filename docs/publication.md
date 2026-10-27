# Publication of derived GLARE extractor outputs

The present schemas contain derived numeric data rather than source face/eye
images. This makes a curated derived-data release plausible, but does not
establish anonymity or certify that unrestricted public release is covered by
the study's consent and ethics approval. Those documents have not been
reviewed here. This assessment concerns current schemas; earlier exports and
diagnostic artifacts must be checked separately.

| Module | Current measurements | Release consideration |
| --- | --- | --- |
| Video timestamp | Frame indices, exact clock/date readings, raw/retry OCR text, lamp measurements and transitions | Exact dates/times can link recordings to attendance or other records. Prefer a documented per-participant relative time origin when absolute dates are unnecessary; review all text, QC and event tables consistently. |
| Py-Feat | AU scores, face-detection status/count/score and frame indices | Current AU CSVs contain no face coordinates, facial landmarks, recognition embeddings or images. They still describe individual behaviour and can be linked to other study data. |
| Pylids | Pupil/eyelid keypoint coordinates and confidence, fitted curves/ellipses, pupil diameter and eye IDs | These contain no iris texture or source pixels. They retain detailed physiological/shape information; keep keypoints if required for reproducible refitting, but assess identifiability and linked health/phenotype variables in the intended release. |

Use a separate publication copy. Keep internal originals intact, including
the keypoints needed to refit pupils at another cutoff. Choose release IDs
whose lookup key remains private. Review the combination of all three outputs
and accompanying demographics, not just each module in isolation. Preserve
within-participant temporal alignment if transforming dates/times; never
silently alter research values or their provenance.

Review manifests (including nested parent manifests from refitting), QC,
OCR retry text, filenames and logs for exact dates,
source file mtimes, paths/usernames, participant mappings and other linkage
fields. Source hashes are not names, but can link to the same video if it is
available elsewhere. Publish a documented, curated provenance record where
necessary and retain the full internal audit record. Do not include original
videos, review galleries, frame images or clips by default: they contain
pixels and need their own release assessment.

Under EU guidance, pseudonymised data that remain re-identifiable are personal
data. Research ethics approval and informed consent support sharing but do
not remove disclosure risks or other data-protection duties. Confirm that
the actual consent covers the intended data types, public repository access
and reuse, rather than only controlled research sharing. Institutional data
protection/research-data staff should confirm the release model. Controlled
access is an option if unrestricted release is not justified.

Neither AU extraction nor pupil fitting should automatically be labelled
special-category biometric identification: that classification depends on
the processing and purpose. Health data or linked sensitive study variables
can require additional safeguards independently.

Sources checked 2026-10-27:

- [European Commission: personal data and pseudonymisation](https://commission.europa.eu/law/law-topic/data-protection/information-business-and-organisations/application-gdpr_en).
- [UK Data Service: preparing data for deposit](https://ukdataservice.ac.uk/help/deposit-data/prepare-your-data-for-deposit/).
- [European Commission: special categories, including biometrics used for unique identification and health data](https://commission.europa.eu/law/law-topic/data-protection/information-individuals_en).
