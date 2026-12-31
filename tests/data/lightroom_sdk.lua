-- A stand-in for the parts of the Lightroom SDK the plugin uses, for test_lightroom_plugin.py.
-- It enforces rules that a plugin breaks easily: a write needs a gate, an error rolls it back, a
-- keyword cannot be read inside the gate that created it, a call that waits needs a task and no gate
-- (nor Lua's own pcall around it), and a script leaves no global behind.

local sdk = {
    -- What the test sets.
    prefs = {},
    photos = {},
    choices = {}, -- what the user changes in the options dialog
    dialog = "ok",
    confirm = "ok",
    busy = 0, -- how many times the catalog is busy
    -- What the plugin did.
    messages = {},
    bezels = {},
    undo = {},
    signals = {},
}
local gate = nil -- in a write gate, the functions that take its changes back
local clock = 0

local function needGate()
    assert(gate, "write outside a write gate")
end

-- What Lightroom does in a call that waits: other tasks run. Lua 5.1 raises an error here if the
-- call is not in a task, or is inside its own pcall.
local function yield()
    assert(not gate, "waits inside a write gate")
    coroutine.yield()
end

local function insert(list, value)
    table.insert(list, value)
    table.insert(gate or {}, function()
        table.remove(list)
    end)
end

local function newKeyword(name, parent)
    local keyword = { children = {}, born = gate }
    local function needOtherGate()
        assert(not gate or keyword.born ~= gate, "keyword read inside its own gate")
    end
    function keyword:getName()
        needOtherGate()
        return name
    end
    function keyword:getChildren()
        needOtherGate()
        return self.children
    end
    function keyword:getParent()
        needOtherGate()
        return parent
    end
    function keyword:path()
        return parent and parent:path() .. "|" .. name or name
    end
    return keyword
end

local roots = {}
local catalog = {}
function catalog:getTargetPhoto()
    return not sdk.nothingSelected and sdk.photos[1] or nil
end
function catalog:getTargetPhotos()
    return sdk.photos
end
function catalog:batchGetRawMetadata(photos, keys)
    yield()
    local metadata = {}
    for _, photo in ipairs(photos) do
        metadata[photo] = {}
        for _, key in ipairs(keys) do
            metadata[photo][key] = assert(photo.raw[key] ~= nil, key) and photo.raw[key]
        end
    end
    return metadata
end
function catalog:getKeywords()
    yield()
    return roots
end
function catalog:createKeyword(name, synonyms, includeOnExport, parent, returnExisting)
    needGate()
    assert(type(synonyms) == "table" and includeOnExport == true and returnExisting == true)
    assert(name ~= sdk.refusedKeyword, "refused keyword")
    assert(not parent or parent.born ~= gate, "parent created in the same gate")
    local keyword = newKeyword(name, parent)
    insert(parent and parent.children or roots, keyword)
    return keyword
end
function catalog:withWriteAccessDo(name, func, timeout)
    assert(not gate, "nested gate")
    assert(timeout.timeout)
    yield()
    if sdk.busy > 0 then
        sdk.busy = sdk.busy - 1
        return "aborted"
    end
    gate = {}
    local ok, problem = pcall(func)
    local takeBack = gate
    gate = nil
    if not ok then
        for number = #takeBack, 1, -1 do
            takeBack[number]()
        end
        error(problem, 0)
    end
    table.insert(sdk.undo, name)
    return "executed"
end

function sdk.addKeyword(name, parent)
    local keyword = newKeyword(name, parent)
    table.insert(parent and parent.children or roots, keyword)
    return keyword
end

function sdk.addPhoto(path, title, caption)
    local photo = { title = title, caption = caption, keywords = {} }
    photo.raw = { path = path, isVideo = path:find("%.mov$") ~= nil }
    local function needText(key)
        assert(key == "title" or key == "caption", key)
    end
    local function needWritable(self)
        needGate()
        assert(not self.removed, "the photo is no longer in the catalog")
    end
    function photo:getRawMetadata(key)
        assert(key == "keywords")
        yield()
        return self.keywords
    end
    function photo:getFormattedMetadata(key)
        needText(key)
        yield()
        return self[key]
    end
    function photo:setRawMetadata(key, value)
        needWritable(self)
        needText(key)
        local old = self[key]
        self[key] = value
        table.insert(gate, function()
            self[key] = old
        end)
    end
    function photo:addKeyword(keyword)
        needWritable(self)
        insert(self.keywords, keyword)
    end
    function photo:keywordPaths()
        local paths = {}
        for number, keyword in ipairs(self.keywords) do
            paths[number] = keyword:path()
        end
        return paths
    end
    table.insert(sdk.photos, photo)
    return photo
end

-- The controls return their own description. One the plugin invents has no entry here, and fails.
local view = { control_spacing = function() end }
for _, name in ipairs({
    "checkbox",
    "column",
    "edit_field",
    "popup_menu",
    "push_button",
    "row",
    "static_text",
}) do
    view[name] = function(_, description)
        return assert(description)
    end
end

-- Set *key* as a user would: through the row of the dialog that has *label*.
local LABELS = {
    titleMode = "Title:",
    captionMode = "Caption:",
    addKeywords = "Keywords:",
    hint = "Hint:",
}
local function choose(contents, key, value)
    assert(contents.bind_to_object == sdk.options, "the dialog is not bound to the options")
    for _, row in ipairs(contents) do
        local label, control = row[1], row[2]
        if label.title == LABELS[key] then
            assert(control.value == key, label.title .. " is bound to " .. control.value)
            local offered = not control.items
            for _, item in ipairs(control.items or {}) do
                offered = offered or item.value == value
            end
            assert(offered, "no such choice: " .. tostring(value))
            sdk.options[key] = value
            return
        end
    end
    error("no row for " .. key)
end

local modules = {
    LrApplication = {
        activeCatalog = function()
            return catalog
        end,
    },
    LrBinding = {
        makePropertyTable = function(context)
            assert(context.addCleanupHandler)
            sdk.options = {}
            return sdk.options
        end,
    },
    LrDialogs = {
        attachErrorDialogToFunctionContext = function() end,
        confirm = function()
            yield()
            return sdk.confirm
        end,
        message = function(title, text)
            yield()
            table.insert(sdk.messages, title .. "\n" .. text)
        end,
        presentModalDialog = function(dialog)
            yield()
            sdk.dialogTitle = dialog.title
            for key, value in pairs(sdk.choices) do
                choose(dialog.contents, key, value)
            end
            return sdk.dialog
        end,
        runOpenPanel = function()
            return sdk.chosenFile and { sdk.chosenFile }
        end,
        showBezel = function(text)
            table.insert(sdk.bezels, text)
        end,
    },
    LrErrors = {
        throwUserError = function(text)
            error("<AgErrorText>" .. text .. "</AgErrorText>", 0)
        end,
    },
    LrFileUtils = {
        exists = function(path)
            local file = io.open(path, "rb")
            if file then
                file:close()
            end
            return file and "file" or false
        end,
        chooseUniqueFileName = function(path)
            return path
        end,
        createAllDirectories = function(path)
            os.execute("mkdir -p '" .. path .. "'")
        end,
        delete = function(path)
            sdk.deleted = path
        end,
    },
    LrFunctionContext = {
        postAsyncTaskWithContext = function(_, func)
            local cleanups = {}
            local task = coroutine.create(func)
            local ok, problem = coroutine.resume(task, {
                addCleanupHandler = function(_, cleanup)
                    table.insert(cleanups, cleanup)
                end,
            })
            while coroutine.status(task) == "suspended" do
                ok, problem = coroutine.resume(task)
            end
            for number = #cleanups, 1, -1 do
                cleanups[number]()
            end
            if not ok then
                error(problem, 0)
            end
        end,
    },
    LrPathUtils = {
        child = function(folder, name)
            return folder .. "/" .. name
        end,
        leafName = function(path)
            return path:match("[^/]*$")
        end,
        getStandardFilePath = function(name)
            assert(name == "home" or name == "temp")
            return sdk.root .. "/" .. name
        end,
    },
    LrPrefs = {
        prefsForPlugin = function()
            return sdk.prefs
        end,
    },
    LrProgressScope = function()
        return {
            setCancelable = function() end,
            setCaption = function(_, caption)
                sdk.progress = caption
            end,
            setPortionComplete = function(_, done, total)
                assert(done <= total, "progress past the end")
            end,
            isCanceled = function()
                return sdk.canceled
            end,
            done = function() end,
        }
    end,
    LrStringUtils = { lower = string.lower },
    LrTasks = {
        -- Lightroom runs tasks side by side. Here the job starts at once, and its end shows at the
        -- next sleep, or after as many signals as the test wants. A process does not end at once
        -- when it gets a signal, so the plugin polls again before it sees the end.
        startAsyncTask = function(func)
            sdk.task = coroutine.create(func)
            assert(coroutine.resume(sdk.task))
            sdk.canceled = sdk.canceled or sdk.signalsToStop ~= nil
        end,
        sleep = function(seconds)
            clock = clock + seconds
            assert(clock < 1000, "the plugin waits forever")
            yield()
            local last = sdk.signals[#sdk.signals]
            local isOver = not last or clock > last.at + 1
            if #sdk.signals >= (sdk.signalsToStop or 0) and isOver then
                assert(coroutine.resume(sdk.task))
            end
        end,
        pcall = function(func, ...)
            -- Unlike Lua's own, it lets a call inside it wait.
            local call = coroutine.create(func)
            local ok, result = coroutine.resume(call, ...)
            while coroutine.status(call) == "suspended" do
                coroutine.yield()
                ok, result = coroutine.resume(call)
            end
            return ok, result
        end,
        execute = function(command)
            local signal, pid = command:match("^kill %-(%u+) (%d+)$")
            if signal then
                yield()
                table.insert(sdk.signals, { signal = signal, pid = pid, at = clock })
                return 0
            end
            sdk.runs = (sdk.runs or 0) + 1
            local status = os.execute(command)
            yield()
            return status
        end,
    },
    LrView = {
        bind = function(binding)
            if type(binding) == "table" then
                assert(sdk.prefs[binding.key] ~= nil, "bound to no setting")
                return binding.transform()
            end
            return binding
        end,
        share = function(key)
            return key
        end,
        osFactory = function()
            return view
        end,
    },
}

function import(name)
    return assert(modules[name], "no stand-in for " .. name)
end
WIN_ENV = false

-- From here on, a misspelled name or a forgotten "local" is an error.
setmetatable(_G, {
    __index = function(_, name)
        error("unknown global " .. name, 2)
    end,
    __newindex = function(_, name)
        error("new global " .. name, 2)
    end,
})

return sdk
