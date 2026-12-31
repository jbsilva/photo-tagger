-- Finds or creates keywords in the catalog.

local LrStringUtils = import("LrStringUtils")

local Keywords = {}

local function keyOf(levels, depth)
    return LrStringUtils.lower(table.concat(levels, "|", 1, depth))
end

local function byName(keywords)
    local found = {}
    for _, keyword in ipairs(keywords) do
        found[LrStringUtils.lower(keyword:getName())] = keyword
    end
    return found
end

-- Return the names of the keywords on *photo* and of all their parents, in lower case, as a set.
function Keywords.namesOn(photo)
    local names = {}
    for _, keyword in ipairs(photo:getRawMetadata("keywords")) do
        while keyword do
            names[LrStringUtils.lower(keyword:getName())] = true
            keyword = keyword:getParent()
        end
    end
    return names
end

-- Return a function that gives the keyword of a path, after creating those the catalog lacks.
--
-- *save* is the one of CatalogWriter. Lightroom cannot read a keyword inside the write gate that
-- created it, so each level of the hierarchy is saved on its own, parents first.
function Keywords.resolve(catalog, paths, save)
    local known = {}
    local siblings = { [""] = byName(catalog:getKeywords()) }

    -- Look up the keywords at *depth*. Return those to create; one with no parent is left out,
    -- because it would land at the top level.
    local function missingAt(depth)
        local missing, listed = {}, {}
        for _, levels in ipairs(paths) do
            if levels[depth] then
                local key, parentKey = keyOf(levels, depth), keyOf(levels, depth - 1)
                local parent = known[parentKey]
                if not (known[key] or listed[key]) and (parent or depth == 1) then
                    siblings[parentKey] = siblings[parentKey] or byName(parent:getChildren())
                    known[key] = siblings[parentKey][LrStringUtils.lower(levels[depth])]
                    if not known[key] then
                        listed[key] = true
                        missing[#missing + 1] = { key = key, name = levels[depth], parent = parent }
                    end
                end
            end
        end
        return missing
    end

    local deepest = 0
    for _, levels in ipairs(paths) do
        deepest = math.max(deepest, #levels)
    end
    for depth = 1, deepest do
        local saved = save(missingAt(depth), function(new)
            new.keyword = catalog:createKeyword(new.name, {}, true, new.parent, true)
        end)
        for _, new in ipairs(saved) do
            known[new.key] = new.keyword or nil
        end
    end

    return function(levels)
        return known[keyOf(levels, #levels)]
    end
end

return Keywords
