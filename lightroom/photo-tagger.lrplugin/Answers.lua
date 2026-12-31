-- What photo-tagger answered, and what of it goes on a photo. No Lightroom SDK here.

local Json = require("Json")

local Answers = {}

local LINE_BYTES = 300

-- Read the finished lines of a run. A line that Cancel cut short, or that is no JSON, is left out:
-- it must not cost the photos of the other lines.
function Answers.parse(text)
    local answers = {}
    for line in text:gmatch("([^\n]*)\n") do
        local ok, answer = pcall(Json.decode, line)
        if ok and type(answer) == "table" then
            answers[#answers + 1] = answer
        end
    end
    return answers
end

-- Map each of *paths* to its answer. *realPaths* is the `real` file of the run.
--
-- photo-tagger names a photo by its real path. Only an equal path counts: a guess by file name can
-- put the tags of one photo on another.
function Answers.match(paths, realPaths, answers)
    local byFile = {}
    for _, answer in ipairs(answers) do
        byFile[answer.file] = answer
    end
    local matched, number = {}, 0
    for real in realPaths:gmatch("(%Z*)%z") do
        number = number + 1
        matched[paths[number]] = byFile[real]
    end
    return matched
end

-- Say whether photo-tagger is older than this plugin needs.
function Answers.tooOld(answers, errors)
    for _, answer in ipairs(answers) do
        if answer.status == "ok" then
            return answer.hierarchical_keywords == nil
        end
    end
    -- 0.12.0 takes one path after -i, and stops at the second one.
    return errors:find("Unused Tokens", 1, true) ~= nil
end

-- Split photo-tagger's first-run notice about telemetry from the rest of its log.
function Answers.splitNotice(errors)
    local first, last = errors:find("photo%-tagger sends anonymous.-\nTurn it off:[^\n]*\n?")
    if not first then
        return nil, errors
    end
    return errors:sub(first, last), errors:sub(1, first - 1) .. errors:sub(last + 1)
end

-- Return the last *count* lines of *text* that are not blank, each cut to fit a dialog.
function Answers.lastLines(text, count)
    local lines = {}
    for line in text:gmatch("[^\r\n]+") do
        if line:find("%S") then
            -- The pattern drops a character that the cut left incomplete.
            lines[#lines + 1] = #line <= LINE_BYTES and line
                or line:sub(1, LINE_BYTES):gsub("[\192-\255]?[\128-\191]*$", "") .. "..."
        end
    end
    return table.concat(lines, "\n", math.max(1, #lines - count + 1))
end

-- Split a keyword path into its levels, without the characters that Lightroom takes for a separator
-- or refuses at the end. Not %s for the blanks: in some locales it matches half of an "à".
local function levelsOf(path)
    local levels = {}
    for level in path:gmatch("[^|]+") do
        level = level:gsub("[,; \t\r\n]+", " "):gsub("^ ", ""):gsub("[ *]+$", "")
        if level ~= "" then
            levels[#levels + 1] = level
        end
    end
    return levels
end

-- Return the keywords of an answer, each as a list of levels, root first.
--
-- The answer names every level of a hierarchy (Animal|Bird beside Animal|Bird|Duck), and each again
-- as a flat keyword. Lightroom adds the parents of a keyword itself, so only the deepest are kept.
-- *lower* folds the case: the two lists can spell one keyword LED and Led.
function Answers.keywords(answer, lower)
    local isParent, isLevel = {}, {}
    local candidates = {}
    for _, path in ipairs(answer.hierarchical_keywords) do
        local levels = levelsOf(path)
        candidates[#candidates + 1] = levels
        for depth, level in ipairs(levels) do
            isLevel[lower(level)] = true
            if depth < #levels then
                isParent[lower(table.concat(levels, "|", 1, depth))] = true
            end
        end
    end
    for _, keyword in ipairs(answer.written_keywords) do
        local levels = levelsOf(keyword)
        if #levels == 1 and not isLevel[lower(levels[1])] then
            candidates[#candidates + 1] = levels
        end
    end
    local kept, seen = {}, {}
    for _, levels in ipairs(candidates) do
        local key = lower(table.concat(levels, "|"))
        if key ~= "" and not isParent[key] and not seen[key] then
            seen[key] = true
            kept[#kept + 1] = levels
        end
    end
    return kept
end

-- Return the title or caption to write, or nil to leave the one the photo has.
function Answers.text(mode, current, generated)
    local isEmpty = (current or "") == ""
    if (generated or "") == "" or mode == "never" or (mode == "empty" and not isEmpty) then
        return nil
    end
    return generated
end

return Answers
