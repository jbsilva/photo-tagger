-- Writes the answers into the catalog.

local LrDialogs = import("LrDialogs")
local LrPathUtils = import("LrPathUtils")
local LrStringUtils = import("LrStringUtils")
local LrTasks = import("LrTasks")

local Answers = require("Answers")
local Keywords = require("Keywords")

local CatalogWriter = {}

local UNDO_NAME = "Photo Tagger"
local WRITE_TIMEOUT = 60 -- seconds

-- While another job holds the catalog (a long import), the user decides how long to wait: the
-- answers took the model a while.
local function askToWait()
    return LrDialogs.confirm(
        "Lightroom is busy with another job",
        "Photo Tagger has tags to save. Wait for the other job, then try again.",
        "Try Again",
        "Discard Tags"
    ) == "ok"
end

-- Return a function that calls *apply* on each of *items* in one write gate, and returns the items
-- it saved. *onError* gets the message of each item that failed.
--
-- An error rolls the whole gate back, so the items are then saved in halves, down to the one that
-- fails (a photo that the user removed meanwhile). It must not cost the others.
local function makeSave(catalog, onError)
    local discarded = false

    local function save(items, apply)
        if discarded or #items == 0 then
            return {}
        end
        local ok, outcome
        repeat
            ok, outcome = LrTasks.pcall(catalog.withWriteAccessDo, catalog, UNDO_NAME, function()
                for _, item in ipairs(items) do
                    apply(item)
                end
            end, { timeout = WRITE_TIMEOUT })
            if ok and outcome == "executed" then
                return items
            end
        until not ok or not askToWait()
        if ok then
            discarded = true
            onError("The tags were not saved, because Lightroom was busy with another job.")
            return {}
        end
        if #items == 1 then
            onError(tostring(outcome))
            return {}
        end

        local middle = math.floor(#items / 2)
        local halves = { {}, {} }
        for number, item in ipairs(items) do
            table.insert(halves[number <= middle and 1 or 2], item)
        end
        local saved = save(halves[1], apply)
        for _, item in ipairs(save(halves[2], apply)) do
            saved[#saved + 1] = item
        end
        return saved
    end

    return save, function()
        return discarded
    end
end

-- Return what *answer* changes on *photo*.
local function changeFor(photo, answer, options)
    local keywords = {}
    if options.addKeywords then
        -- As photo-tagger does: a keyword the photo has at another place of the tree is not new.
        local present = Keywords.namesOn(photo)
        for _, levels in ipairs(Answers.keywords(answer, LrStringUtils.lower)) do
            if not present[LrStringUtils.lower(levels[#levels])] then
                keywords[#keywords + 1] = levels
            end
        end
    end
    local title = photo:getFormattedMetadata("title")
    local caption = photo:getFormattedMetadata("caption")
    return {
        photo = photo,
        title = Answers.text(options.titleMode, title, answer.title),
        caption = Answers.text(options.captionMode, caption, answer.description),
        keywords = keywords,
    }
end

local function applyChange(change, keywordOf)
    if change.title then
        change.photo:setRawMetadata("title", change.title)
    end
    if change.caption then
        change.photo:setRawMetadata("caption", change.caption)
    end
    for _, levels in ipairs(change.keywords) do
        local keyword = keywordOf(levels)
        if keyword then
            change.photo:addKeyword(keyword)
        end
    end
end

-- Write *answers*, a map of paths, on the photos of *byPath*. *onError* gets each problem.
--
-- Return how many photos were tagged, and whether the user gave up on a busy catalog.
function CatalogWriter.write(catalog, byPath, answers, options, onError)
    local changes, keywordPaths = {}, {}
    for path, answer in pairs(answers) do
        local name = LrPathUtils.leafName(path)
        if answer.status == "ok" then
            for _, photo in ipairs(byPath[path]) do
                local ok, change = LrTasks.pcall(changeFor, photo, answer, options)
                if ok then
                    changes[#changes + 1] = change
                    for _, levels in ipairs(change.keywords) do
                        keywordPaths[#keywordPaths + 1] = levels
                    end
                else
                    onError(name .. ": " .. tostring(change))
                end
            end
        else
            onError(name .. ": " .. (answer.error ~= "" and answer.error or "failed"))
        end
    end

    local save, isDiscarded = makeSave(catalog, onError)
    local keywordOf = Keywords.resolve(catalog, keywordPaths, save)
    local saved = save(changes, function(change)
        applyChange(change, keywordOf)
    end)
    return #saved, isDiscarded()
end

return CatalogWriter
