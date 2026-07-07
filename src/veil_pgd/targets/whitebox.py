"""Client for the klaus-3 white-box ViT endpoints (P0 of the pivot).

Talks to /vit/* on the vision service. Lets the Mac score a candidate's
decoy-direction margin against CLIP/SigLIP encoders and probe input gradients,
without any torch locally.
"""

from __future__ import annotations

import httpx

from veil_pgd.util.imaging import to_png_bytes


class WhiteBoxClient:
    def __init__(self, service_url: str, timeout: float = 120.0):
        self._client = httpx.Client(base_url=service_url, timeout=timeout)

    def health(self) -> dict:
        r = self._client.get("/vit/health")
        r.raise_for_status()
        return r.json()

    def load(self, model_id: str) -> dict:
        r = self._client.post("/vit/load", json={"model_id": model_id})
        r.raise_for_status()
        return r.json()

    def score(self, image, truth: str, decoy: str, model_id: str = "openclip:ViT-B-32",
              clean=None) -> dict:
        """Return {sim_truth, sim_decoy, margin, [clean_margin, delta_margin,
        away_from_clean]}. margin = cos(img,decoy) - cos(img,truth)."""
        files = {"image": ("cand.png", to_png_bytes(image), "image/png")}
        if clean is not None:
            files["clean"] = ("clean.png", to_png_bytes(clean), "image/png")
        data = {"truth": truth, "decoy": decoy, "model_id": model_id}
        r = self._client.post("/vit/score", files=files, data=data)
        r.raise_for_status()
        return r.json()

    def zero_shot(self, image, labels: list[str], model_id: str = "openclip:ViT-B-32") -> dict:
        files = {"image": ("img.png", to_png_bytes(image), "image/png")}
        data = {"labels": "\n".join(labels), "model_id": model_id}
        r = self._client.post("/vit/zero_shot", files=files, data=data)
        r.raise_for_status()
        return r.json()["similarity"]

    def grad_region(self, image, truth: str, decoy: str,
                    model_id: str = "openclip:ViT-B-32", region=None,
                    step_eps: float = 0.01) -> dict:
        import json as _json

        files = {"image": ("cand.png", to_png_bytes(image), "image/png")}
        data = {"truth": truth, "decoy": decoy, "model_id": model_id,
                "region_json": _json.dumps(region), "step_eps": str(step_eps)}
        r = self._client.post("/vit/grad_region", files=files, data=data)
        r.raise_for_status()
        return r.json()

    def pgd_region(self, image, truth: str, decoy: str,
                   model_id: str = "openclip:ViT-B-32", region=None, mask=None,
                   eps: float = 0.0627, steps: int = 60, step_size: float = 0.0078,
                   return_image: bool = True):
        """Run PGD confined to a box (region) or an editable mask. Returns the
        score dict; if return_image, adds `image` as a decoded PIL.Image."""
        import base64
        import io
        import json as _json

        from PIL import Image

        files = {"image": ("img.png", to_png_bytes(image), "image/png")}
        if mask is not None:
            files["mask"] = ("mask.png", to_png_bytes(mask), "image/png")
        data = {"truth": truth, "decoy": decoy, "model_id": model_id,
                "region_json": _json.dumps(region), "eps": str(eps),
                "steps": str(steps), "step_size": str(step_size),
                "return_image": str(return_image).lower()}
        r = self._client.post("/vit/pgd_region", files=files, data=data)
        r.raise_for_status()
        out = r.json()
        if out.get("image_png_b64"):
            out["image"] = Image.open(io.BytesIO(base64.b64decode(out.pop("image_png_b64"))))
        return out

    def close(self) -> None:
        self._client.close()
