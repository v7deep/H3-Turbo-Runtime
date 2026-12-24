"""The wire format contains asset IDs, never local paths or executable options."""
from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from runtime.geometry import from_seconds
from runtime.recipe import load_recipe, validate_steps

Asset = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class Guide(StrictModel):
    at_seconds: float | None = Field(default=None, ge=0)
    frame_idx: int | None = None
    image: Asset | None = None
    images: list[Asset] | None = Field(default=None, min_length=1)
    video: Asset | None = None
    audio: Asset | None = None

    @model_validator(mode="after")
    def check(self):
        if (self.at_seconds is None) == (self.frame_idx is None):
            raise ValueError("Use exactly one of at_seconds or frame_idx")
        visuals = sum(item is not None for item in (self.image, self.images, self.video))
        if visuals > 1 or not (visuals or self.audio):
            raise ValueError("A guide needs up to one visual source and/or audio")
        return self


class VideoReference(StrictModel):
    path: Asset
    audio: bool | Asset = False


class References(StrictModel):
    images: list[Asset] = Field(default_factory=list)
    videos: list[VideoReference] = Field(default_factory=list)
    audios: list[Asset] = Field(default_factory=list)
    image_size: Literal["match", "max"] = "match"

    @model_validator(mode="after")
    def check(self):
        if not (self.images or self.videos or self.audios):
            raise ValueError("references must contain media")
        return self


class VideoRequest(StrictModel):
    model: Literal["h3-turbo"] = "h3-turbo"
    prompt: str = ""
    example: Literal["nora"] | None = None
    first_frame: Asset | None = None
    last_frame: Asset | None = None
    guides: list[Guide] = Field(default_factory=list)
    references: References | None = None
    width: int = 832
    height: int = 480
    duration: float = 5.0
    output_fps: int = 24
    steps: int | None = None
    seed: int = Field(default=4106, ge=0, lt=2**64)
    audio: bool = True
    strategy: Literal["fast", "stream"] = "fast"
    head_group: int | None = None
    reserve_vram: float | None = Field(default=None, ge=0)
    lora_cache_mib: int = Field(default=0, ge=0)

    @property
    def variant(self):
        return "ref2va" if self.references else "fl2va"

    @property
    def geometry(self):
        return from_seconds(self.duration, width=self.width, height=self.height, output_fps=self.output_fps)

    @model_validator(mode="after")
    def check(self):
        geometry = self.geometry
        media = self.first_frame or self.last_frame or self.guides or self.references
        if self.example:
            if media or self.prompt or geometry != from_seconds(5):
                raise ValueError("nora uses the bundled 832x480, 5s, 24 fps condition without other inputs")
        elif not (media or self.prompt.strip()):
            raise ValueError("Provide a prompt, media or the nora example")
        if self.steps is None:
            self.steps = 8 if self.references else 4
        validate_steps(load_recipe(self.variant), self.steps)
        if self.head_group is not None and (
            self.strategy != "stream" or self.head_group not in (1, 2, 4, 7, 8, 14, 28, 56)
        ):
            raise ValueError("head_group is for stream only and must divide 56")
        return self

    def conditioning(self, assets):
        """Translate only validated IDs to absolute internal paths for the encoder."""
        def resolve(asset):
            path = assets / asset
            if path.is_symlink() or not path.is_file():
                raise ValueError(f"Unknown asset {asset}")
            return str(path)

        data = {"prompt": self.prompt.strip(), "duration_s": self.duration, "seed": self.seed,
                "width": self.width, "height": self.height, "output_fps": self.output_fps,
                "guides": [], "references": {}}
        for key in ("first_frame", "last_frame"):
            if asset := getattr(self, key):
                data[key] = resolve(asset)
        for guide in self.guides:
            item = guide.model_dump(exclude_none=True)
            for key in ("image", "video", "audio"):
                if key in item:
                    item[key] = resolve(item[key])
            if "images" in item:
                item["images"] = [resolve(asset) for asset in item["images"]]
            data["guides"].append(item)
        if refs := self.references:
            data["references"] = {
                "images": [resolve(asset) for asset in refs.images],
                "audios": [resolve(asset) for asset in refs.audios],
                "videos": [{"path": resolve(video.path),
                            "audio": resolve(video.audio) if isinstance(video.audio, str) else video.audio}
                           for video in refs.videos],
                "image_size": refs.image_size,
            }
        return data
