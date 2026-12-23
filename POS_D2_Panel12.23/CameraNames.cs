using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using System.Runtime.InteropServices.ComTypes;

[ComImport, Guid("29840822-5B84-11D0-BD3B-00A0C911CE86"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
interface ICreateDevEnum {
    [PreserveSig] int CreateClassEnumerator(ref Guid category, out IEnumMoniker devices, int flags);
}
[ComImport, Guid("55272A00-42CB-11CE-8135-00AA004BB851"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
interface IPropertyBag {
    [PreserveSig] int Read([MarshalAs(UnmanagedType.LPWStr)] string name, [MarshalAs(UnmanagedType.Struct)] out object value, IntPtr log);
    [PreserveSig] int Write([MarshalAs(UnmanagedType.LPWStr)] string name, ref object value);
}
public class CameraNames {
    public static string[] List() {
        var names = new List<string>();
        var devices = (ICreateDevEnum)Activator.CreateInstance(Type.GetTypeFromCLSID(new Guid("62BE5D10-60EB-11D0-BD3B-00A0C911CE86")));
        var category = new Guid("860BB310-5D01-11D0-BD3B-00A0C911CE86");
        IEnumMoniker iterator;
        int status = devices.CreateClassEnumerator(ref category, out iterator, 0);
        if (status < 0) Marshal.ThrowExceptionForHR(status);
        if (iterator == null) return names.ToArray();
        var item = new IMoniker[1];
        while (iterator.Next(1, item, IntPtr.Zero) == 0) {
            string name = "Camera";
            try {
                object bag, value;
                var iid = typeof(IPropertyBag).GUID;
                item[0].BindToStorage(null, null, ref iid, out bag);
                if (((IPropertyBag)bag).Read("FriendlyName", out value, IntPtr.Zero) == 0) name = Convert.ToString(value);
            } catch (COMException) {}
            names.Add(name);
        }
        return names.ToArray();
    }
}
