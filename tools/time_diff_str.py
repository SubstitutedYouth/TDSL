"""
This tool is to calculate the time between start and end
return "ms:us" is diff < 1s
or return "day:hour:minute:second"
"""


def time_diff_str(start_time, end_time):
    """
    calculate the time from start to end
    """
    # calculate the time(seconds)
    diff_time = end_time - start_time

    # if diff_time < 1s, then use ms
    if diff_time < 1:
        milliseconds = int(diff_time * 1000)
        microseconds = int((diff_time * 1000) % 1)
        return f"{milliseconds}ms:{microseconds}us" if milliseconds != 0 else f"{microseconds}us"

    # calculate days, hours, minutes, seconds
    days = int(diff_time // (24 * 3600))
    diff_time %= 24 * 3600
    hours = int(diff_time // 3600)
    diff_time %= 3600
    minutes = int(diff_time // 60)
    seconds = int(diff_time % 60)

    # build str to describe
    time_str = ""
    if days > 0:
        time_str += f"{days}d:"
    if hours > 0 or days > 0:
        time_str += f"{hours}h:"
    if minutes > 0 or days > 0 or hours > 0:
        time_str += f"{minutes}m:"

    time_str += f"{seconds}s"
    return time_str
