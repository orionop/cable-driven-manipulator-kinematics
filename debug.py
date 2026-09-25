import asyncio, qtm

async def test():
    conn = await qtm.connect('10.61.6.107')
    packet = await conn.get_current_frame(components=['6d'])
    result = packet.get_6d()
    print("type:", type(result))
    print("len:", len(result))
    print("result[0]:", result[0])
    print("result[1]:", result[1])
    body = result[1][0]
    print("body:", body)
    print("type(body):", type(body))
    print("dir(body):", [a for a in dir(body) if not a.startswith('_')])

asyncio.run(test())
