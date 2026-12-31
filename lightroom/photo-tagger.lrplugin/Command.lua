-- How to run photo-tagger: where it is, and the shell script of one run. No Lightroom SDK here.

local Command = {}

-- Lightroom starts with a bare PATH, which lacks the folders photo-tagger and ExifTool live in.
function Command.folders(home, user)
    return {
        home .. "/.local/bin",
        home .. "/.pixi/bin",
        "/opt/homebrew/bin",
        "/usr/local/bin",
        home .. "/.nix-profile/bin",
        "/etc/profiles/per-user/" .. user .. "/bin",
        "/run/current-system/sw/bin",
        "/opt/local/bin",
    }
end

-- Return the photo-tagger to run: the one the user chose, or else the first one found, or nil.
function Command.find(chosen, folders, isFile)
    if chosen ~= "" then
        return chosen:sub(1, 1) == "/" and isFile(chosen) and chosen or nil
    end
    for _, folder in ipairs(folders) do
        local path = folder .. "/photo-tagger"
        if isFile(path) then
            return path
        end
    end
    return nil
end

function Command.quote(text)
    return "'" .. text:gsub("'", "'\\''") .. "'"
end

-- Split *paths* into lists of at most *most* paths and *bytes* bytes on a command line.
function Command.batches(paths, most, bytes)
    local batches, size = {}, 0
    for _, path in ipairs(paths) do
        local batch = batches[#batches]
        if not batch or #batch == most or size + #path + 1 > bytes then
            batch, size = {}, 0
            batches[#batches + 1] = batch
        end
        batch[#batch + 1] = path
        size = size + #path + 1
    end
    return batches
end

-- A dry run, because Lightroom does the writing. --overwrite-keywords leaves the keywords of the
-- file out of the answer: the catalog may have dropped them since. The rest undoes settings of the
-- configuration file: the copyright fields, whose mistakes would stop the run, the filters, which
-- would skip a selected photo, and the reports, which the run would replace.
local FLAGS = table.concat({
    "--dry-run --json --write-keywords --overwrite-keywords",
    "--no-write-copyright",
    "--no-skip-tagged --newer-than 1800-01-01 --older-than 9000-01-01",
    "--skip-from skipped --append-to-skip-file skipped",
    "--csv-file report.csv --summary-file summary.json",
    "--no-notify --no-progress --console-log-level WARNING",
}, " ")

-- Return the script of one run, which leaves these files in *job.folder*:
--   pid:     the process to stop on Cancel; the shell becomes photo-tagger, so the id stays right
--   real:    the real path of each photo, each closed by a NUL, and empty for a file that is gone
--   answers: a line of JSON per photo
--   errors:  the log
--
-- photo-tagger gets the real paths, because it names a photo by them. It refuses a whole run that
-- names a missing file, so those are left out. The background loop ends a run that Lightroom left
-- behind when it quit: nobody would read its answers.
function Command.script(job)
    local quote = Command.quote
    local photos = {}
    for number, path in ipairs(job.paths) do
        photos[number] = quote(path)
    end
    -- A conda environment has its ExifTool beside photo-tagger.
    local search = job.program:match("^(.*)/") .. ":" .. table.concat(job.folders, ":")
    local hint = job.hint:find("%S") and quote("--hint=" .. job.hint) or ""
    return table.concat({
        "cd " .. quote(job.folder) .. " || exit 1",
        "echo $$ >pid",
        "export PATH=" .. quote(search) .. ':"$PATH"',
        "set -- " .. table.concat(photos, " "),
        "for photo do",
        "    shift",
        -- Some versions of realpath also answer for a file that is gone.
        [[    real=$([ -e "$photo" ] && /bin/realpath "$photo" 2>/dev/null)]],
        [[    printf '%s\0' "$real"]],
        [[    [ -z "$real" ] || set -- "$@" "$real"]],
        "done >real",
        "[ $# -gt 0 ] || exit 0",
        "while kill -0 $$; do",
        "    kill -0 $PPID || kill -TERM $$",
        "    sleep 2",
        "done >/dev/null 2>&1 &",
        ('exec %s %s %s -i "$@" >answers 2>errors'):format(quote(job.program), FLAGS, hint),
        "",
    }, "\n")
end

return Command
