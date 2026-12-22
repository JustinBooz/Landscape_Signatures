# ADE scene segmentation does not protect the photographed apparatus boundary

25 September 2026, exploratory five-photo smoke on exact archived 224-pixel
review images. The locally cached `nvidia/segformer-b4-finetuned-ade-512-512`
snapshot `2641fd1e2893964d8d473d8cf65a906cb0bff071` was loaded without
network access using `baukultur_vpr`, slow image processor and GPU 1.
The model calls all of Google road g1226164's last two 8×8 rows `road`,
which correctly protects that clear pavement. It also calls **81%** of
Mapillary sequence g9767227's last row `road` despite the visible dark
windshield/dashboard strip; pano CH g4976544's last row is **77%** `road`
despite the bonnet/camera rig; expansion dashboard g14734402's last row
is **72%** `road`. Thus a second pretrained road class map reproduces the
central false-rescue error of the earlier Mapillary Vistas model. The
Commons tunnel-portal photo g8741663 mixes road, wall, ceiling and
bridge labels; class fractions alone do not decide which regions show
enclosed space. This five-photo smoke is not a full model evaluation or
a source-wide error rate. It is sufficient to reject ADE `road` as an
automatic veto of the atom-role nuisance candidate. Paved-road and
apparatus boundaries still need actual localized photographic evidence.
