-- Library > Plug-in Extras > Tag Selected Photos: the whole run, from the dialog to the report.

local LrApplication = import("LrApplication")
local LrDialogs = import("LrDialogs")
local LrErrors = import("LrErrors")
local LrFileUtils = import("LrFileUtils")
local LrFunctionContext = import("LrFunctionContext")
local LrPathUtils = import("LrPathUtils")
local LrProgressScope = import("LrProgressScope")

local Answers = require("Answers")
local CatalogWriter = require("CatalogWriter")
local Command = require("Command")
local OptionsDialog = require("OptionsDialog")
local Runner = require("Runner")
local Settings = require("Settings")

-- The answers of a batch are written before the next one starts, so this is the most that a crash
-- costs.
local BATCH_PHOTOS = 500
local BATCH_BYTES = 200000 -- macOS takes about 1 MB on a command line
local LOG_LINES = 5
local REPORTED_PROBLEMS = 5

-- Return the paths of the photos, those of the videos, and the catalog entries of each path: a
-- virtual copy shares its master's file.
local function groupByPath(catalog, photos)
    local stills, videos, byPath = {}, {}, {}
    local metadata = catalog:batchGetRawMetadata(photos, { "path", "isVideo" })
    for _, photo in ipairs(photos) do
        local path = metadata[photo].path
        if byPath[path] then
            table.insert(byPath[path], photo)
        else
            byPath[path] = { photo }
            table.insert(metadata[photo].isVideo and videos or stills, path)
        end
    end
    return stills, videos, byPath
end

-- The videos get batches of their own: without the video extra, photo-tagger refuses a whole run
-- that names one, and the photos would be lost with it.
local function makeBatches(stills, videos)
    local batches = Command.batches(stills, BATCH_PHOTOS, BATCH_BYTES)
    for _, batch in ipairs(Command.batches(videos, BATCH_PHOTOS, BATCH_BYTES)) do
        batches[#batches + 1] = batch
    end
    return batches
end

local function makeTempFolder(context)
    local temp = LrPathUtils.getStandardFilePath("temp")
    local folder =
        LrFileUtils.chooseUniqueFileName(LrPathUtils.child(temp, "photo-tagger-lightroom"))
    LrFileUtils.createAllDirectories(folder)
    context:addCleanupHandler(function()
        LrFileUtils.delete(folder)
    end)
    return folder
end

-- Count the photos of *paths* that got no answer: all of them, and those whose file is not there.
local function countUnanswered(paths, answers, byPath)
    local unanswered, missing = 0, 0
    for _, path in ipairs(paths) do
        if not answers[path] then
            unanswered = unanswered + #byPath[path]
            if LrFileUtils.exists(path) ~= "file" then
                missing = missing + #byPath[path]
            end
        end
    end
    return unanswered, missing
end

-- Analyze and write each batch. Return what report needs.
local function tagBatches(catalog, batches, byPath, run)
    local result = { tagged = 0, missing = 0, problems = {}, notice = nil }
    local function onError(problem)
        table.insert(result.problems, problem)
    end
    local done = 0
    for number, paths in ipairs(batches) do
        if run.isCanceled() then
            break
        end
        local answers, byAnswer, log, succeeded = Runner.run({
            program = run.program,
            folders = Settings.folders(),
            hint = run.options.hint,
            paths = paths,
            folder = LrPathUtils.child(run.folder, tostring(number)),
        }, function(count)
            run.onProgress(done + count)
        end, run.isCanceled)

        local notice, errors = Answers.splitNotice(log)
        result.notice = result.notice or notice
        if Answers.tooOld(answers, errors) then
            LrErrors.throwUserError(
                "This photo-tagger is too old for the plugin. Update photo-tagger."
            )
        end
        -- After Cancel too: the model already spent the time on these answers.
        local tagged, discarded =
            CatalogWriter.write(catalog, byPath, byAnswer, run.options, onError)
        local unanswered, missing = countUnanswered(paths, byAnswer, byPath)
        result.tagged = result.tagged + tagged
        result.missing = result.missing + missing
        if not succeeded and unanswered > missing then
            local reason = Answers.lastLines(errors, LOG_LINES)
            onError(reason ~= "" and reason or "photo-tagger stopped and gave no reason.")
        end
        if discarded then
            break
        end
        done = done + #paths
    end
    return result
end

local function report(result, total, canceled)
    -- After the run: a dialog in the middle would hold up the next batches.
    if result.notice then
        LrDialogs.message("About photo-tagger", result.notice, "info")
    end
    local summary = ("Photo Tagger tagged %d of %d"):format(result.tagged, total)
    if canceled or (result.tagged == total and #result.problems == 0) then
        LrDialogs.showBezel(summary)
        return
    end
    local lines = {}
    if result.missing > 0 then
        lines[1] = ("Files not found (offline or moved): %d."):format(result.missing)
    end
    for number, problem in ipairs(result.problems) do
        if number > REPORTED_PROBLEMS then
            lines[#lines + 1] = ("And %d more."):format(#result.problems - REPORTED_PROBLEMS)
            break
        end
        lines[#lines + 1] = problem
    end
    if #lines == 0 then
        lines[1] = "photo-tagger gave no answer for the others."
    end
    LrDialogs.message(summary, table.concat(lines, "\n\n"), "warning")
end

local function main(context)
    LrDialogs.attachErrorDialogToFunctionContext(context)
    if WIN_ENV then
        LrDialogs.message("Photo Tagger", "This plugin runs on macOS only for now.", "info")
        return
    end
    local program = Settings.program()
    if not program then
        LrDialogs.message(
            "photo-tagger was not found",
            "Install it, or choose the program in File > Plug-in Manager > Photo Tagger.",
            "critical"
        )
        return
    end
    local catalog = LrApplication.activeCatalog()
    -- With no selection, getTargetPhotos returns the whole filmstrip. The menu is off then, but
    -- not when the view holds thousands of photos.
    if not catalog:getTargetPhoto() then
        LrDialogs.message("Photo Tagger", "Select the photos to tag first.", "info")
        return
    end
    local photos = catalog:getTargetPhotos()
    local options = OptionsDialog.ask(context, #photos)
    if not options then
        return
    end

    local progress = LrProgressScope({ title = "Photo Tagger", functionContext = context })
    progress:setCancelable(true)
    local function isCanceled()
        return progress:isCanceled()
    end
    local stills, videos, byPath = groupByPath(catalog, photos)
    local files = #stills + #videos
    local result = tagBatches(catalog, makeBatches(stills, videos), byPath, {
        program = program,
        options = options,
        folder = makeTempFolder(context),
        isCanceled = isCanceled,
        onProgress = function(count)
            progress:setPortionComplete(count, files)
            progress:setCaption(("%d of %d"):format(count, files))
        end,
    })
    local canceled = isCanceled()
    progress:done()
    report(result, #photos, canceled)
end

LrFunctionContext.postAsyncTaskWithContext("photo-tagger", main)
