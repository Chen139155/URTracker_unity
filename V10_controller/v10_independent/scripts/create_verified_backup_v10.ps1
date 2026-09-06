param(
    [Parameter(Mandatory = $true)]
    [string]$StageName,
    [Parameter(Mandatory = $true)]
    [string]$TestSummary,
    [string[]]$ArtifactPaths = @()
)

$ErrorActionPreference = "Stop"
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$Timestamp = Get-Date -Format "yyyyMMdd_HHmmss"
$Backup = Join-Path $Root ("backups\{0}_{1}" -f $StageName, $Timestamp)
if (Test-Path -LiteralPath $Backup) {
    throw "Backup path already exists: $Backup"
}
New-Item -ItemType Directory -Path $Backup | Out-Null

function Get-RelativeRows {
    param([string[]]$InputPaths)
    $rows = foreach ($inputPath in $InputPaths) {
        $absolute = Join-Path $Root $inputPath
        if (-not (Test-Path -LiteralPath $absolute)) {
            throw "Backup input does not exist: $absolute"
        }
        $item = Get-Item -LiteralPath $absolute
        $files = if ($item.PSIsContainer) {
            Get-ChildItem -LiteralPath $item.FullName -Recurse -File
        } else {
            @($item)
        }
        foreach ($file in $files) {
            if (
                $file.FullName -match '[\\/]__pycache__[\\/]' -or
                $file.FullName -match '[\\/]\.pytest_cache[\\/]' -or
                $file.Extension -eq '.pyc'
            ) {
                continue
            }
            $rootUri = [Uri]($Root.TrimEnd('\') + '\')
            $fileUri = [Uri]$file.FullName
            $relative = [Uri]::UnescapeDataString(
                $rootUri.MakeRelativeUri($fileUri).ToString()
            )
            [pscustomobject]@{
                Path = $relative
                FullPath = $file.FullName
                Hash = (Get-FileHash -Algorithm SHA256 -LiteralPath $file.FullName).Hash
            }
        }
    }
    return @($rows | Sort-Object Path -Unique)
}

function Write-Zip {
    param(
        [string]$ZipPath,
        [object[]]$Rows
    )
    Add-Type -AssemblyName System.IO.Compression
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $stream = [System.IO.File]::Open(
        $ZipPath,
        [System.IO.FileMode]::CreateNew
    )
    try {
        $archive = [System.IO.Compression.ZipArchive]::new(
            $stream,
            [System.IO.Compression.ZipArchiveMode]::Create,
            $false
        )
        try {
            foreach ($row in $Rows) {
                $entry = $archive.CreateEntry(
                    $row.Path,
                    [System.IO.Compression.CompressionLevel]::Optimal
                )
                $entryStream = $entry.Open()
                $fileStream = [System.IO.File]::OpenRead($row.FullPath)
                try {
                    $fileStream.CopyTo($entryStream)
                } finally {
                    $fileStream.Dispose()
                    $entryStream.Dispose()
                }
            }
        } finally {
            $archive.Dispose()
        }
    } finally {
        $stream.Dispose()
    }
}

function Test-Zip {
    param(
        [string]$ZipPath,
        [object[]]$Rows
    )
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $expected = @{}
    foreach ($row in $Rows) {
        $expected[$row.Path] = $row.Hash
    }
    $archive = [System.IO.Compression.ZipFile]::OpenRead($ZipPath)
    try {
        $entries = @($archive.Entries | Where-Object { $_.Name -ne '' })
        $duplicateCount = @(
            $entries | Group-Object FullName | Where-Object Count -gt 1
        ).Count
        if ($duplicateCount -ne 0 -or $entries.Count -ne $Rows.Count) {
            return [pscustomobject]@{
                Valid = $false
                EntryCount = $entries.Count
                DuplicateCount = $duplicateCount
            }
        }
        $sha = [System.Security.Cryptography.SHA256]::Create()
        try {
            foreach ($entry in $entries) {
                if (-not $expected.ContainsKey($entry.FullName)) {
                    return [pscustomobject]@{
                        Valid = $false
                        EntryCount = $entries.Count
                        DuplicateCount = $duplicateCount
                    }
                }
                $entryStream = $entry.Open()
                try {
                    $hashBytes = $sha.ComputeHash($entryStream)
                    $actualHash = [BitConverter]::ToString($hashBytes).Replace('-', '')
                } finally {
                    $entryStream.Dispose()
                }
                if ($actualHash -ne $expected[$entry.FullName]) {
                    return [pscustomobject]@{
                        Valid = $false
                        EntryCount = $entries.Count
                        DuplicateCount = $duplicateCount
                    }
                }
            }
        } finally {
            $sha.Dispose()
        }
        return [pscustomobject]@{
            Valid = $true
            EntryCount = $entries.Count
            DuplicateCount = $duplicateCount
        }
    } finally {
        $archive.Dispose()
    }
}

$sourceInputs = @(
    '.gitignore',
    'README.md',
    'configs',
    'docs',
    'scripts',
    'src',
    'tests'
)
$sourceRows = @(Get-RelativeRows -InputPaths $sourceInputs)
$artifactRows = @(Get-RelativeRows -InputPaths $ArtifactPaths)

$sourceManifest = Join-Path $Backup 'source_manifest.csv'
$artifactManifest = Join-Path $Backup 'artifact_manifest.csv'
$sourceRows | Select-Object Path, Hash | Export-Csv -NoTypeInformation -Encoding UTF8 $sourceManifest
$artifactRows | Select-Object Path, Hash | Export-Csv -NoTypeInformation -Encoding UTF8 $artifactManifest
$sourceRows.Path | Set-Content -Encoding UTF8 (Join-Path $Backup 'source_filelist.txt')
$artifactRows.Path | Set-Content -Encoding UTF8 (Join-Path $Backup 'artifact_filelist.txt')

$sourceZip = Join-Path $Backup 'source_snapshot.zip'
$artifactZip = Join-Path $Backup 'stage_artifacts.zip'
Write-Zip -ZipPath $sourceZip -Rows $sourceRows
Write-Zip -ZipPath $artifactZip -Rows $artifactRows
$sourceCheck = Test-Zip -ZipPath $sourceZip -Rows $sourceRows
$artifactCheck = Test-Zip -ZipPath $artifactZip -Rows $artifactRows
$valid = $sourceCheck.Valid -and $artifactCheck.Valid

$verification = [ordered]@{
    Valid = $valid
    CreatedAt = (Get-Date).ToString('o')
    Python = 'C:\Users\123\.conda\envs\DL\python.exe'
    Tests = $TestSummary
    SourceFileCount = $sourceRows.Count
    ArtifactFileCount = $artifactRows.Count
    SourceArchiveEntryCount = $sourceCheck.EntryCount
    ArtifactArchiveEntryCount = $artifactCheck.EntryCount
    DuplicateSourcePaths = $sourceCheck.DuplicateCount
    DuplicateArtifactPaths = $artifactCheck.DuplicateCount
    SourceSHA256 = (Get-FileHash -Algorithm SHA256 $sourceZip).Hash
    ArtifactsSHA256 = (Get-FileHash -Algorithm SHA256 $artifactZip).Hash
}
$verification | ConvertTo-Json | Set-Content -Encoding UTF8 (Join-Path $Backup 'verification.json')
if (-not $valid) {
    throw "Backup verification failed: $Backup"
}
Write-Output $Backup
