-- The plugin's section in the Plug-in Manager: where photo-tagger is.

local LrDialogs = import("LrDialogs")
local LrView = import("LrView")

local Settings = require("Settings")

local function chooseProgram(prefs)
    local chosen = LrDialogs.runOpenPanel({
        title = "Choose the photo-tagger program",
        canChooseFiles = true,
        canChooseDirectories = false,
        allowsMultipleSelection = false,
    })
    if chosen then
        prefs.program = chosen[1]
    end
end

local function sections(f)
    local prefs = Settings.prefs()
    return {
        {
            title = "Photo Tagger",
            bind_to_object = prefs,
            f:row({
                f:static_text({ title = "photo-tagger program:" }),
                f:edit_field({
                    value = LrView.bind("program"),
                    width_in_chars = 40,
                    immediate = true,
                }),
                f:push_button({
                    title = "Choose...",
                    action = function()
                        chooseProgram(prefs)
                    end,
                }),
            }),
            f:static_text({
                -- The transform runs at each edit, so the line shows whether the new path works.
                title = LrView.bind({
                    key = "program",
                    transform = function()
                        return "Found now: " .. (Settings.program() or "nothing")
                    end,
                }),
                width_in_chars = 80,
            }),
            f:static_text({
                title = "Leave the field empty to search the usual folders.\n"
                    .. "The model comes from photo-tagger's configuration file.",
                height_in_lines = 2,
            }),
        },
    }
end

return { sectionsForTopOfDialog = sections }
