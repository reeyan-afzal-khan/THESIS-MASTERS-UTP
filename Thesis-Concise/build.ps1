<#
.SYNOPSIS
    Compile the concise thesis: Thesis-Concise\main.tex -> Thesis-Concise\main.pdf.

.DESCRIPTION
    A copy of scripts\build_thesis.ps1 that builds this folder instead of Thesis\.
    pdfLaTeX -> bibtex8 -> pdfLaTeX -> pdfLaTeX, run inside Thesis-Concise\ - the
    same steps as the LaTeX Workshop recipe in .vscode\settings.json.

    bibtex8 stands in for biber, which Windows Smart App Control blocks
    (biber.exe is unsigned); main.tex sets biblatex's backend to match.
    bibtex8 warnings (exit code 1, e.g. a key missing from ref.bib) are
    reported and the build goes on; errors (exit code 2+) stop it.

    The build is in place on purpose: biblatex always reads a main.bbl that
    sits next to main.tex, so building into another folder would keep using
    the shipped main.bbl and silently ignore edits to ref.bib.  Every build
    artefact is git-ignored (Thesis-Concise\.gitignore), so a build leaves the
    tracked sources untouched.

.EXAMPLE
    .\Thesis-Concise\build.ps1
#>
$miktex = "$env:LOCALAPPDATA\Programs\MiKTeX\miktex\bin\x64"
if (-not (Get-Command pdflatex -ErrorAction SilentlyContinue) -and (Test-Path $miktex)) {
    $env:Path = "$miktex;$env:Path"            # MiKTeX installed after this shell started
}
if (-not (Get-Command pdflatex -ErrorAction SilentlyContinue)) {
    throw "pdflatex not found - install MiKTeX first:  winget install MiKTeX.MiKTeX"
}

Push-Location $PSScriptRoot
try {
    $latexArgs = "-interaction=nonstopmode", "-halt-on-error", "-file-line-error", "-synctex=1", "main.tex"
    # A build cut off mid-run leaves a truncated main.aux that makes every later
    # first pass fail, so if the first pass fails, delete these and retry once
    # (as LaTeX Workshop's clean-and-retry does).
    $auxFiles = "main.aux", "main.bbl", "main.blg", "main-blx.bib", "main.bcf", "main.run.xml",
                "main.toc", "main.lof", "main.lot", "main.out", "main.sym", "main.sub",
                "main.syc", "main.suc", "main.synctex(busy)", "main.synctex.gz(busy)"
    $steps = "pdflatex", "bibtex8", "pdflatex", "pdflatex"
    $retried = $false
    for ($i = 0; $i -lt $steps.Count; $i++) {
        $step = $steps[$i]
        Write-Host "==> $step"
        if ($step -eq "bibtex8") {
            bibtex8 --wolfgang main | Out-Null
            if ($LASTEXITCODE -eq 1) {           # warnings only
                Select-String -Path main.blg -Pattern "^Warning--" | ForEach-Object { Write-Warning $_.Line }
                continue
            }
        } else {
            pdflatex @latexArgs | Out-Null
        }
        if ($LASTEXITCODE -and $i -eq 0 -and -not $retried) {
            Write-Warning "First pass failed - deleting auxiliary files and retrying once"
            Remove-Item -LiteralPath $auxFiles -ErrorAction SilentlyContinue
            $retried = $true
            $i--
            continue
        }
        if ($LASTEXITCODE) {
            $log = if ($step -eq "bibtex8") { "main.blg" } else { "main.log" }
            Select-String -Path $log -Pattern "^!|^\S+:\d+: |ERROR|error message|^I was expecting|^I couldn't" |
                Select-Object -First 5 | ForEach-Object { $_.Line }
            throw "$step failed - see Thesis-Concise\$log"
        }
    }
    $undefined = Select-String -Path main.log -Pattern "There were undefined (references|citations)"
    if ($undefined) { Write-Warning "main.log reports undefined references or citations" }
    $pages = (Select-String -Path main.log -Pattern "Output written on main\.pdf \((\d+) pages").Matches.Groups[1].Value
    Write-Host "`nBuilt Thesis-Concise\main.pdf ($pages pages)"
}
finally {
    Pop-Location
}
