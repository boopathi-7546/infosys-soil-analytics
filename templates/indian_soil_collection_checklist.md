# Indian Soil Field Collection & Verification Checklist

> **Note:** All IDs below (e.g. `IN-TN-FARM001-SAMPLE001`) are illustrative format examples, not real collected records.

## Pre-Collection
- [ ] Farmer informed consent recorded (`consent_id`, `consent_verified = true`).
- [ ] Unique `farm_id` and `field_id` registered; GPS coordinates recorded.
- [ ] Clean sample bags, permanent markers, scale card, and color reference card packed.

## In-Field Sampling & Raw-Soil Photography
- [ ] Sample registered via `POST /api/soil-samples` with unique `sample_id` (`IN-<STATE>-FARM###-SAMPLE###`) and `collection_linkage_id`.
- [ ] Composite soil collected (`0–15 cm` standard depth, `5–8` cores mixed).
- [ ] Raw-soil photograph captured **before** lab drying/sieving/extraction (`pre_bagging_in_situ`, `composite_tray_pre_quartering`, or `core_exposed_face` — **never** `liquid_extract`).
- [ ] Image uploaded via `POST /api/fields/{field_id}/images` with `soil_sample_id`, `photo_capture_stage`, and lighting/camera metadata.

## Laboratory Submission & Evidence Verification
- [ ] Physical bag submitted to accredited lab with `sample_id` and `collection_linkage_id`.
- [ ] Lab measurements entered via `POST /api/fields/{field_id}/soil-tests` with exact units and analytical methods (`verification_status` defaults to `user_entered_unverified`).
- [ ] Original lab report (PDF/JPEG/PNG) uploaded via `POST /api/soil-tests/{test_id}/evidence`.
- [ ] Independent reviewer (`is_reviewer = true`, not submitter/owner) approves via `POST /api/soil-tests/{test_id}/evidence/approve` (`EVIDENCE_APPROVED` + `laboratory_verified`).
- [ ] Run `python -m ml.validate_indian_soil_collection_data` before exporting for hybrid model training.

