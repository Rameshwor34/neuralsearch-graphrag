# Install the Visual C++ build tools so the pybind11 HNSW extension can compile.
# Run as a normal user; winget handles the elevation prompt.
$ErrorActionPreference = "Continue"

Write-Host "Installing CMake (Kitware.CMake) ..."
winget install --id Kitware.CMake --accept-source-agreements --accept-package-agreements

Write-Host "Installing MSVC Build Tools with the VCTools workload ..."
winget install --id Microsoft.VisualStudio.2022.BuildTools `
  --accept-source-agreements --accept-package-agreements `
  --override "--wait --quiet --norestart --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"

Write-Host "MSVC_DONE"
