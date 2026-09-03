"""Single source of truth for the context-tower input layout.

Used by data.py to build batches and by model.py to size the input head.

Field categories
----------------
- coords: 2-D (norm_easting, norm_northing) -> Fourier features.
- numerics: continuous, standardized at load time. NaN-able ones get a
  paired binary mask channel and the NaN is replaced with 0.
- categoricals: small/mid-cardinality fields with learned embedding tables.
  cardinality counts the *data* values; the embedding table is sized
  cardinality + 1 so index 0 is reserved as the missing/unknown bucket
  and data indices live in 1..cardinality. **data.py is the sole place
  this +1 shift is applied** — the model code does not validate it, so
  forgetting the shift would silently map real class 0 into the missing
  bucket. Treat the convention as a hard contract.
- hash_categoricals: high-cardinality strings hashed into n_hash buckets.
- nuisances: same kind as categoricals but flagged for reference-fixing at
  inference time. Listed separately so data.py knows what to override.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class CategoricalField:
    name: str
    cardinality: int
    embed_dim: int


@dataclass(frozen=True)
class HashCategoricalField:
    name: str
    n_hash: int
    embed_dim: int


@dataclass(frozen=True)
class NumericField:
    name: str
    nullable: bool = False


@dataclass(frozen=True)
class FeatureSpec:
    coord_fourier_bands: int = 12
    # Log-spaced wavelengths in normed-coord units (coords are normed to ~[-1, 1]
    # over the CH bbox, ~500 km × 350 km). lambda=1.0 corresponds to a half-bbox
    # wavelength (~250 km); lambda=0.005 corresponds to ~1.25 km. Each band emits
    # (sin, cos) per axis, so 4 * n_bands features total. Note: these are
    # *wavelengths*, not Gaussian sigmas in the Tancik et al. sense — keep the
    # ordering wavelength_min <= wavelength_max.
    coord_fourier_wavelength_min: float = 0.005
    coord_fourier_wavelength_max: float = 1.0

    numerics: tuple[NumericField, ...] = field(default_factory=tuple)
    categoricals: tuple[CategoricalField, ...] = field(default_factory=tuple)
    hash_categoricals: tuple[HashCategoricalField, ...] = field(default_factory=tuple)
    nuisance_categoricals: tuple[CategoricalField, ...] = field(default_factory=tuple)

    def coord_feature_dim(self) -> int:
        return 4 * self.coord_fourier_bands

    def numeric_feature_dim(self) -> int:
        dim = 0
        for n in self.numerics:
            dim += 2 if n.nullable else 1
        return dim

    def categorical_feature_dim(self) -> int:
        return sum(c.embed_dim for c in self.categoricals)

    def hash_categorical_feature_dim(self) -> int:
        return sum(c.embed_dim for c in self.hash_categoricals)

    def nuisance_feature_dim(self) -> int:
        return sum(c.embed_dim for c in self.nuisance_categoricals)

    def context_input_dim(self) -> int:
        return (
            self.coord_feature_dim()
            + self.numeric_feature_dim()
            + self.categorical_feature_dim()
            + self.hash_categorical_feature_dim()
            + self.nuisance_feature_dim()
        )


def coords_only_feature_spec() -> FeatureSpec:
    """The forward-path spec: the context tower sees only Fourier-encoded coords.

    This is the spec used to train the continuous landscape-signature field
    (overview.md sec.6). The location side is a pure function of LV95 position,
    the image side is the DINOv3 embedding, and the manifold binds them. The
    image->location direction (InfoNCE + the MDN density head) therefore
    conditions on the image embedding ALONE — satisfying the sec.6.4 leakage
    contract by construction.
    """
    return FeatureSpec(
        coord_fourier_bands=12,
        coord_fourier_wavelength_min=0.005,
        coord_fourier_wavelength_max=1.0,
    )


def coords_hires_feature_spec() -> FeatureSpec:
    """Retrieval-push variant of the coords-only spec (2026-07-06 phase-4).

    Same leakage-safety (pure function of LV95 position), more positional
    resolution: 16 bands down to wavelength 0.002 normed = 500 m E / 350 m N
    (coords_only stops at 1.25 km E). Gives the context tower the frequency
    capacity to represent sub-km field structure; whether the IMAGE side can
    exploit it is exactly the time-boxed retrieval question.
    """
    return FeatureSpec(
        coord_fourier_bands=16,
        coord_fourier_wavelength_min=0.002,
        coord_fourier_wavelength_max=1.0,
    )


def default_feature_spec() -> FeatureSpec:
    """Rich context spec (manifest + geodata + LABES + nuisances).

    LEAKAGE CONTRACT (overview.md sec.6.4): these geodata/LABES covariates are
    *derived from location* and MUST NOT be fed to the context tower in the
    image->location forward path — doing so lets the model represent the sidecars
    instead of the visual field, and they are unavailable at inference for a new
    image anyway. This spec is retained ONLY for the reverse location->signature
    direction and as auxiliary-target plumbing; it is NOT the training forward
    path (use [[coords_only_feature_spec]] for that).

    NaN-able numerics get a paired mask channel. Cardinalities verified
    against the manifest + geodata on 2026-05-26. LABES neu17 (747 distinct
    strings) and neu18 (586 distinct strings) are hashed rather than enumerated
    because their cardinality far exceeds anything reasonable for a learned
    table and BAFU can add new categories without warning. `stl_typ_nr` is
    not yet on disk and is omitted; re-add when the per-point column lands.
    """
    numerics = (
        NumericField("elevation_m", nullable=True),
        NumericField("slope_deg", nullable=True),
        NumericField("aspect_sin", nullable=True),
        NumericField("aspect_cos", nullable=True),
        NumericField("nearest_road_distance_m"),
        NumericField("road_density_100m"),
        NumericField("road_density_250m"),
        NumericField("nearest_rail_distance_m"),
        NumericField("nearest_station_distance_m"),
        NumericField("nearest_river_distance_m"),
        NumericField("nearest_lake_distance_m"),
        NumericField("nearest_water_distance_m"),
        NumericField("nearest_forest_distance_m"),
        NumericField("nearest_building_distance_m"),
        NumericField("building_density_100m"),
        NumericField("building_density_250m"),
        NumericField("nearest_gwr_distance_m"),
        NumericField("nearest_building_year", nullable=True),
        NumericField("nearest_building_floors", nullable=True),
        NumericField("nearest_building_height_proxy_m", nullable=True),
        NumericField("nearest_building_dwellings", nullable=True),
        NumericField("nearest_building_area_m2", nullable=True),
        NumericField("nearest_settlement_distance_m"),
        # LABES indicators (all numeric except neu17/neu18 which are categorical strings)
        NumericField("labes_ind1_wald", nullable=True),
        NumericField("labes_ind2_veraenderung_lw_flaeche", nullable=True),
        NumericField("labes_ind2a_nutzungsvielfalt_lw", nullable=True),
        NumericField("labes_ind3_flaechenverbrauch_siedlung"),
        NumericField("labes_ind4_verkehr_flaeche_laenge"),
        NumericField("labes_ind7_versiegelung"),
        NumericField("labes_ind8_bauen_ausserhalb_bauzone", nullable=True),
        NumericField("labes_ind9_zerschneidung", nullable=True),
        NumericField("labes_ind14_licht", nullable=True),
        NumericField("labes_ind15_naturueberlassene_flaeche"),
        NumericField("labes_ind17a_soemmerungsweiden", nullable=True),
        NumericField("labes_ind31a_gewaesserabschnitte_frei_begehbar"),
        NumericField("labes_ind32_anlagefrei"),
        NumericField("labes_ind35_erschliessung_fuss_wanderwege", nullable=True),
        NumericField("labes_ind36_zersiedlung_wup", nullable=True),
        NumericField("labes_ind_neu2_abgeschiedenheit", nullable=True),
        NumericField("labes_ind_neu7_leitungen"),
        NumericField("labes_ind_neu9_windanlagen"),
        NumericField("labes_ind_neu12_landwirtschaftliche_intensitaet", nullable=True),
        NumericField("labes_ind_neu12_lwi_raw_2019", nullable=True),
        NumericField("labes_ind_neu14_ndvi_input_2020", nullable=True),
        NumericField("labes_ind_neu14_staedtisches_gruen_pct", nullable=True),
        NumericField("labes_ind23_ortsbindung", nullable=True),
        NumericField("labes_ind24_landschaftsschoenheit", nullable=True),
        NumericField("labes_ind25_besonderheit", nullable=True),
        NumericField("labes_ind27_informationsgehalt", nullable=True),
        NumericField("labes_ind29_faszination", nullable=True),
        NumericField("labes_ind30_authentizitaet", nullable=True),
        NumericField("labes_ind_neu16_erholungsnutzung", nullable=True),
        NumericField("labes_ind_neu20_grundnutzungen", nullable=True),
        NumericField("labes_ind_neu22_gesamturteil", nullable=True),
        NumericField("labes_ind_neu23_kulturelle_landschaftswerte", nullable=True),
    )

    categoricals = (
        CategoricalField("landcover_class", cardinality=15, embed_dim=8),
        CategoricalField("nearest_road_class", cardinality=22, embed_dim=8),
        CategoricalField("canton", cardinality=26, embed_dim=8),
        CategoricalField("in_forest", cardinality=2, embed_dim=4),
        CategoricalField("nearest_building_category", cardinality=7, embed_dim=4),
        CategoricalField("nearest_building_class", cardinality=27, embed_dim=8),
        CategoricalField("municipality_name", cardinality=2109, embed_dim=32),
    )

    hash_categoricals = (
        HashCategoricalField("pano_id", n_hash=2**14, embed_dim=16),
        HashCategoricalField("nearest_settlement_name", n_hash=2**13, embed_dim=12),
        HashCategoricalField("nearest_station_name", n_hash=2**13, embed_dim=12),
        HashCategoricalField("labes_ind_neu17_landschaftscharakter", n_hash=2**10, embed_dim=8),
        HashCategoricalField("labes_ind_neu18_landschaftsveraenderung", n_hash=2**10, embed_dim=8),
    )

    nuisance_categoricals = (
        CategoricalField("source", cardinality=5, embed_dim=4),
        CategoricalField("image_type", cardinality=2, embed_dim=4),
        CategoricalField("suffix", cardinality=5, embed_dim=4),
        CategoricalField("is_ugc", cardinality=2, embed_dim=4),
    )

    return FeatureSpec(
        numerics=numerics,
        categoricals=categoricals,
        hash_categoricals=hash_categoricals,
        nuisance_categoricals=nuisance_categoricals,
    )
