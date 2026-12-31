-- The dialog before a run: what to write, and a hint for the model.

local LrBinding = import("LrBinding")
local LrDialogs = import("LrDialogs")
local LrView = import("LrView")

local Settings = require("Settings")

local OptionsDialog = {}

local MODES = {
    { title = "Fill in if empty", value = "empty" },
    { title = "Replace", value = "replace" },
    { title = "Leave alone", value = "never" },
}
-- The hint is not one of them: a fact about one set of photos is wrong for the next.
local SAVED = { "titleMode", "captionMode", "addKeywords" }

-- Ask about *count* photos. Return the options, or nil after Cancel, which saves none of them.
function OptionsDialog.ask(context, count)
    local prefs = Settings.prefs()
    -- Not the prefs themselves: a bound control would save a choice before the user confirms it.
    local options = LrBinding.makePropertyTable(context)
    options.hint = ""
    for _, key in ipairs(SAVED) do
        options[key] = prefs[key]
    end

    local f = LrView.osFactory()
    local bind = LrView.bind
    local labelWidth = LrView.share("label")
    local function row(label, control)
        return f:row({ f:static_text({ title = label, width = labelWidth }), control })
    end
    local button = LrDialogs.presentModalDialog({
        title = count == 1 and "Tag 1 photo" or ("Tag %d photos"):format(count),
        actionVerb = "Tag",
        contents = f:column({
            bind_to_object = options,
            spacing = f:control_spacing(),
            row("Title:", f:popup_menu({ items = MODES, value = bind("titleMode") })),
            row("Caption:", f:popup_menu({ items = MODES, value = bind("captionMode") })),
            row("Keywords:", f:checkbox({ title = "Add", value = bind("addKeywords") })),
            row(
                "Hint:",
                f:edit_field({
                    value = bind("hint"),
                    width_in_chars = 40,
                    immediate = true,
                    tooltip = "A fact about all these photos, such as the place or the event.",
                })
            ),
        }),
    })
    if button ~= "ok" then
        return nil
    end
    local chosen = { hint = options.hint or "" }
    for _, key in ipairs(SAVED) do
        chosen[key] = options[key]
        prefs[key] = options[key]
    end
    return chosen
end

return OptionsDialog
