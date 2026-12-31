-- A small JSON reader: Lightroom has none. It reads the lines of `photo-tagger --json`.

local Json = {}

local ESCAPES = {
    ['"'] = '"',
    ["\\"] = "\\",
    ["/"] = "/",
    b = "\b",
    f = "\f",
    n = "\n",
    r = "\r",
    t = "\t",
}

local parseValue

local function fail(text, at, what)
    error(string.format("Invalid JSON at character %d: %s", at, what), 0)
end

local function skipBlanks(text, at)
    return text:find("[^ \t\r\n]", at) or #text + 1
end

local function utf8(code)
    local char, floor = string.char, math.floor
    if code < 0x80 then
        return char(code)
    elseif code < 0x800 then
        return char(0xC0 + floor(code / 0x40), 0x80 + code % 0x40)
    elseif code < 0x10000 then
        return char(
            0xE0 + floor(code / 0x1000),
            0x80 + floor(code / 0x40) % 0x40,
            0x80 + code % 0x40
        )
    end
    return char(
        0xF0 + floor(code / 0x40000),
        0x80 + floor(code / 0x1000) % 0x40,
        0x80 + floor(code / 0x40) % 0x40,
        0x80 + code % 0x40
    )
end

local function parseUnicode(text, at)
    -- *at* is the first hex digit. A character past U+FFFF comes as two escapes.
    local hex = text:match("^%x%x%x%x", at)
    if not hex then
        fail(text, at, "bad \\u escape")
    end
    local code = tonumber(hex, 16)
    if code >= 0xD800 and code < 0xDC00 then
        local low = text:match("^\\u([dD][c-fC-F]%x%x)", at + 4)
        if low then
            code = 0x10000 + (code - 0xD800) * 0x400 + tonumber(low, 16) - 0xDC00
            return utf8(code), at + 10
        end
    end
    return utf8(code), at + 4
end

local function parseString(text, at)
    local parts = {}
    at = at + 1
    while true do
        local stop = text:find('["\\]', at)
        if not stop then
            fail(text, at, "unfinished string")
        end
        parts[#parts + 1] = text:sub(at, stop - 1)
        if text:sub(stop, stop) == '"' then
            return table.concat(parts), stop + 1
        end
        local escape = text:sub(stop + 1, stop + 1)
        if escape == "u" then
            parts[#parts + 1], at = parseUnicode(text, stop + 2)
        elseif ESCAPES[escape] then
            parts[#parts + 1], at = ESCAPES[escape], stop + 2
        else
            fail(text, stop, "bad escape")
        end
    end
end

local function parseArray(text, at)
    local list = {}
    at = skipBlanks(text, at + 1)
    if text:sub(at, at) == "]" then
        return list, at + 1
    end
    while true do
        list[#list + 1], at = parseValue(text, at)
        at = skipBlanks(text, at)
        local mark = text:sub(at, at)
        if mark == "]" then
            return list, at + 1
        elseif mark ~= "," then
            fail(text, at, "expected , or ]")
        end
        at = at + 1
    end
end

local function parseObject(text, at)
    local object = {}
    at = skipBlanks(text, at + 1)
    if text:sub(at, at) == "}" then
        return object, at + 1
    end
    while true do
        at = skipBlanks(text, at)
        if text:sub(at, at) ~= '"' then
            fail(text, at, "expected a key")
        end
        local key
        key, at = parseString(text, at)
        at = skipBlanks(text, at)
        if text:sub(at, at) ~= ":" then
            fail(text, at, "expected :")
        end
        object[key], at = parseValue(text, at + 1)
        at = skipBlanks(text, at)
        local mark = text:sub(at, at)
        if mark == "}" then
            return object, at + 1
        elseif mark ~= "," then
            fail(text, at, "expected , or }")
        end
        at = at + 1
    end
end

function parseValue(text, at)
    at = skipBlanks(text, at)
    local first = text:sub(at, at)
    if first == '"' then
        return parseString(text, at)
    elseif first == "{" then
        return parseObject(text, at)
    elseif first == "[" then
        return parseArray(text, at)
    end
    local word = text:match("^%a+", at)
    if word == "true" then
        return true, at + 4
    elseif word == "false" then
        return false, at + 5
    elseif word == "null" then
        return nil, at + 4
    end
    local digits = text:match("^-?%d[%d%.eE+-]*", at)
    if not (digits and tonumber(digits)) then
        fail(text, at, "unexpected character")
    end
    return tonumber(digits), at + #digits
end

-- Return the value that *text* holds. A null becomes nil, so its key is absent.
function Json.decode(text)
    local value, at = parseValue(text, 1)
    if skipBlanks(text, at) <= #text then
        fail(text, at, "text after the value")
    end
    return value
end

return Json
