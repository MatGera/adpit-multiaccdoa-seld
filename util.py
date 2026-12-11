# util.py -- The few things every program in this directory needs: a log
# function, UTC time stamps, and a connection to the MQTT broker.
#
# See LICENSE for copyright and license information.

import datetime
import os
import sys
import time

# -----------------------------------------------------------------------------
# Logging
# -----------------------------------------------------------------------------

LL_WARNING = 0
LL_NOTICE = 1
LL_DEBUG = 2

verbosity = LL_NOTICE   # Messages above this level are discarded.
role = '-'              # One char telling which program wrote the line.

# Log in the same format Redis uses, because it is a good format: the pid
# and the role tell you who is talking when several programs share a
# terminal, the milliseconds tell you about timing, and the single char
# mark ('#' warning, '*' notice, '.' debug) is easy to grep.
#
#   4313:E 14 Mar 17:59:28.123 * Connected to MQTT broker localhost
#
# The message is formatted printf-style only if arguments are given, so a
# message containing a '%' and no arguments is printed as it is.
def log(level, fmt, *args):
    if level > verbosity:
        return
    now = time.time()
    stamp = time.strftime('%d %b %H:%M:%S', time.localtime(now))
    msg = fmt % args if args else fmt
    sys.stderr.write('%d:%s %s.%03d %s %s\n' %
                     (os.getpid(), role, stamp, int(now * 1000) % 1000,
                      '#*.'[level], msg))
    sys.stderr.flush()

# -----------------------------------------------------------------------------
# Time
# -----------------------------------------------------------------------------

# Time stamps on the wire are ISO 8601 in UTC with milliseconds, like
# "2026-02-21T17:59:28.123Z". Inside the programs they are Unix time
# floats, which are trivial to compare and to store.
def iso_time(t):
    dt = datetime.datetime.fromtimestamp(t, datetime.timezone.utc)
    return dt.isoformat(timespec='milliseconds').replace('+00:00', 'Z')

def parse_time(s):
    dt = datetime.datetime.fromisoformat(s.replace('Z', '+00:00'))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=datetime.timezone.utc)
    return dt.timestamp()

# -----------------------------------------------------------------------------
# MQTT
# -----------------------------------------------------------------------------

# Connect to 'broker' ("host" or "host:port") and start the paho network
# thread. The connection is asynchronous and paho reconnects by itself
# forever, so this function never fails because the broker is down: a
# device that boots before the network is up must simply start working
# when the network comes back.
#
# 'tls' is None, or "ca.pem" for server authentication only, or
# "ca.pem,cert.pem,key.pem" for mutual TLS, which is how devices should be
# authenticated in production: the broker maps the certificate common name
# to the client and its ACL allows it to publish only on its own topics.
#
# on_connect(client) is called at every (re)connection, so this is the
# place to subscribe: subscriptions don't survive a new clean session.
#
# 'queue' limits the messages kept in memory while disconnected (0 means
# no limit). It is set here because paho refuses to change it once the
# connection is up, which with a local broker is almost immediately.
def mqtt_connect(broker, client_id, tls=None, on_connect=None,
                 on_message=None, queue=0):
    import paho.mqtt.client as mqtt

    host, _, port = broker.partition(':')
    port = int(port) if port else (8883 if tls else 1883)
    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2,
                         client_id=client_id)
    client.max_queued_messages_set(queue)
    if tls:
        ca, cert, key = (tls.split(',') + [None, None])[:3]
        client.tls_set(ca_certs=ca, certfile=cert, keyfile=key)

    def connected(client, userdata, flags, reason, properties):
        if reason.is_failure:
            log(LL_WARNING, 'MQTT broker %s refused connection: %s',
                broker, reason)
            return
        log(LL_NOTICE, 'Connected to MQTT broker %s', broker)
        if on_connect:
            on_connect(client)

    def disconnected(client, userdata, flags, reason, properties):
        if reason.is_failure:
            log(LL_WARNING, 'Lost connection to MQTT broker %s (%s), '
                'reconnecting', broker, reason)
        else:
            log(LL_NOTICE, 'Disconnected from MQTT broker %s', broker)

    client.on_connect = connected
    client.on_disconnect = disconnected
    if on_message:
        client.on_message = on_message
    client.reconnect_delay_set(1, 30)
    client.connect_async(host, port)
    client.loop_start()
    return client
