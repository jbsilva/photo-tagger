-- Runs photo-tagger on one batch of photos, and stops it when the user cancels.

local LrFileUtils = import("LrFileUtils")
local LrPathUtils = import("LrPathUtils")
local LrTasks = import("LrTasks")

local Answers = require("Answers")
local Command = require("Command")

local Runner = {}

local POLL_SECONDS = 0.5
-- What stops a run, and how many seconds each gets before the next. INT lets the photos in flight
-- finish, within the default request timeout of 60 seconds; only then does photo-tagger print the
-- answers of a shoot (session_gap_minutes).
local STOPS = {
    { signal = "INT", wait = 90 },
    { signal = "TERM", wait = 10 },
    { signal = "KILL", wait = 0 },
}

local function readFile(path)
    local file = io.open(path, "rb")
    if not file then
        return ""
    end
    local text = file:read("*a")
    file:close()
    return text
end

local function writeFile(path, text)
    local file = assert(io.open(path, "wb"))
    file:write(text)
    file:close()
end

-- Return a function to call at each poll after Cancel. It sends the next signal when it is due.
local function stopper(pidFile)
    local sent, wait = 0, 0
    return function()
        wait = wait - POLL_SECONDS
        local pid = readFile(pidFile):match("^%d+")
        local stop = STOPS[sent + 1]
        if pid and stop and wait <= 0 then
            sent, wait = sent + 1, stop.wait
            LrTasks.execute(("kill -%s %s"):format(stop.signal, pid))
        end
    end
end

-- Run *job* (see Command.script) and wait for its end. *onProgress* gets the count of answers.
--
-- Return the answers, a map of each path to its answer, the log, and whether the run succeeded.
function Runner.run(job, onProgress, isCanceled)
    local function inFolder(name)
        return LrPathUtils.child(job.folder, name)
    end
    LrFileUtils.createAllDirectories(job.folder)
    -- A script file, because nothing says how long a command LrTasks.execute takes. "exec" makes
    -- Lightroom the parent of the script, which watches for its end.
    writeFile(inFolder("run.sh"), Command.script(job))

    local status
    LrTasks.startAsyncTask(function()
        local ran, code =
            LrTasks.pcall(LrTasks.execute, "exec /bin/sh " .. Command.quote(inFolder("run.sh")))
        status = ran and code or 1
    end)
    local stop = stopper(inFolder("pid"))
    while status == nil do
        LrTasks.sleep(POLL_SECONDS)
        local _, count = readFile(inFolder("answers")):gsub("\n", "")
        onProgress(count)
        if status == nil and isCanceled() then
            stop()
        end
    end

    local answers = Answers.parse(readFile(inFolder("answers")))
    local matched = Answers.match(job.paths, readFile(inFolder("real")), answers)
    return answers, matched, readFile(inFolder("errors")), status == 0
end

return Runner
