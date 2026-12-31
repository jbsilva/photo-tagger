-- The saved settings, and the photo-tagger they lead to.

local LrFileUtils = import("LrFileUtils")
local LrPathUtils = import("LrPathUtils")
local LrPrefs = import("LrPrefs")

local Command = require("Command")

local Settings = {}

local DEFAULTS = {
    program = "",
    titleMode = "empty",
    captionMode = "empty",
    addKeywords = true,
}

function Settings.prefs()
    local prefs = LrPrefs.prefsForPlugin()
    for key, value in pairs(DEFAULTS) do
        if prefs[key] == nil then
            prefs[key] = value
        end
    end
    return prefs
end

function Settings.folders()
    local home = LrPathUtils.getStandardFilePath("home")
    return Command.folders(home, LrPathUtils.leafName(home))
end

function Settings.program()
    return Command.find(Settings.prefs().program, Settings.folders(), function(path)
        return LrFileUtils.exists(path) == "file"
    end)
end

return Settings
