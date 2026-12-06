from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient


def test_end_to_end_api_matching_guard_review_and_tenant_isolation(
    client: TestClient, sample_images: dict[str, Path]
) -> None:
    # 1. Ingest images for tenant alpha
    ingest_resp = client.post(
        "/images/ingest",
        headers={"X-Tenant-ID": "alpha"},
        json={
            "images": [
                {"filename": "red_fox_autumn.jpg", "storage_path": str(sample_images["red_fox_autumn.jpg"])},
                {"filename": "gray_wolf_forest.jpg", "storage_path": str(sample_images["gray_wolf_forest.jpg"])},
                {"filename": "domestic_dog_grass.jpg", "storage_path": str(sample_images["domestic_dog_grass.jpg"])},
                {"filename": "blurry_low_confidence.jpg", "storage_path": str(sample_images["blurry_low_confidence.jpg"])},
            ]
        },
    )
    assert ingest_resp.status_code == 201
    assert ingest_resp.json()["newly_created"] == 4

    # 2. Run batch job synchronously via API
    job_resp = client.post(
        "/jobs/vision-batch?sync=true",
        headers={"X-Tenant-ID": "alpha"},
        json={"idempotency_key": "alpha-batch-1"},
    )
    assert job_resp.status_code == 202
    job_data = job_resp.json()
    assert job_data["status"] == "completed"
    assert job_data["flagged_items"] == 1

    # 3. Tenant isolation: tenant beta sees 0 images
    beta_imgs = client.get("/images", headers={"X-Tenant-ID": "beta"})
    assert beta_imgs.status_code == 200
    assert beta_imgs.json() == []

    # 4. Create fox post using Latin synonym Vulpes vulpes
    post_resp = client.post(
        "/posts",
        headers={"X-Tenant-ID": "alpha"},
        json={
            "external_id": "vulpes-1",
            "title": "Observing Vulpes vulpes in woodland habitats",
            "body": "Wild fox species thrive across autumn forests with keen hearing.",
        },
    )
    assert post_resp.status_code == 201
    post_id = post_resp.json()["id"]

    # 5. Query matching images -> red fox ranks first
    match_resp = client.get(f"/posts/{post_id}/images", headers={"X-Tenant-ID": "alpha"})
    assert match_resp.status_code == 200
    match_data = match_resp.json()
    assert match_data["status"] == "matched"
    assert match_data["best_match"]["subject"] == "red fox"
    suggestion_id = match_data["best_match"]["suggestion_id"]

    # 6. Force wolf check -> rejected by guard
    alpha_imgs = client.get("/images", headers={"X-Tenant-ID": "alpha"}).json()
    wolf = next(i for i in alpha_imgs if i["tag"]["subject"] == "gray wolf")
    forced = client.post(
        f"/posts/{post_id}/match-check",
        headers={"X-Tenant-ID": "alpha"},
        json={"image_id": wolf["id"]},
    )
    assert forced.status_code == 200
    assert forced.json()["guard_passed"] is False
    assert "Animal category mismatch" in forced.json()["guard_reason"]

    # 7. Approve suggestion via Review API
    approve = client.post(
        f"/reviews/{suggestion_id}/approve",
        headers={"X-Tenant-ID": "alpha"},
        json={"reviewer": "editor@flyrank.dev", "notes": "Accurate fox photo"},
    )
    assert approve.status_code == 200
    assert approve.json()["decision"] == "approved"

    # 8. Out-of-domain post -> no_confident_match
    nomatch_post = client.post(
        "/posts",
        headers={"X-Tenant-ID": "alpha"},
        json={
            "external_id": "quantum-1",
            "title": "Quantum computing microchip error correction",
            "body": "Cryogenic server architectures and superconducting qubits.",
        },
    ).json()
    nomatch_resp = client.get(
        f"/posts/{nomatch_post['id']}/images",
        headers={"X-Tenant-ID": "alpha"},
    )
    assert nomatch_resp.status_code == 200
    assert nomatch_resp.json()["status"] == "no_confident_match"

    # 9. Boundary validation -> clean 4xx, never 500
    bad_tenant = client.get("/images", headers={"X-Tenant-ID": "invalid tenant!"})
    assert bad_tenant.status_code == 400
    bad_post = client.post(
        "/posts",
        headers={"X-Tenant-ID": "alpha"},
        json={"external_id": "", "title": "hi", "body": "short"},
    )
    assert bad_post.status_code == 422
