using System;
using System.Reflection;
using System.Windows;
using System.Windows.Threading;
using System.Globalization;
using System.Diagnostics;
using System.IO;
class PulseLink {
 const BindingFlags flags=BindingFlags.Public|BindingFlags.NonPublic|BindingFlags.Instance;
 static object Field(object o,string name){return o.GetType().GetField(name,flags).GetValue(o);}
 static object Prop(object o,string name){return o.GetType().GetProperty(name,flags).GetValue(o,null);}
 [STAThread] static void Main(string[] args){

  System.Threading.Thread.CurrentThread.CurrentCulture=CultureInfo.InvariantCulture;
  var app=new Application();
  var type=Assembly.LoadFrom(Path.GetFullPath(args[0])).GetType("PulseStudio.Studio",true);
  var studio=Activator.CreateInstance(type,true);
  var win=(Window)Field(studio,"window");
  var buf=Field(studio,"samples");
  var view=buf.GetType().GetMethod("View",flags);
  var tick=new DispatcherTimer();
  tick.Interval=TimeSpan.FromMilliseconds(100);
  long last=0;
  bool test=args.Length>1;
  int steps=0;
  if(!test && Console.IsInputRedirected){
   var input=new System.Threading.Thread(delegate(){
    Console.ReadLine();
    win.Dispatcher.BeginInvoke(new Action(win.Close));
   });
   input.IsBackground=true;
   input.Start();
  }
  tick.Tick+=delegate {
   if(test){
    if(++steps>3){win.Close();return;}
    var raw=System.Text.Encoding.ASCII.GetBytes("W,123,321\r\nW,124,322\r\n");
    type.GetMethod("ProcessBytes",flags).Invoke(studio,new object[]{raw,raw.Length});
   }
   long total=Convert.ToInt64(Prop(buf,"Total"));
   if(total<last){Console.WriteLine("RESET");last=0;}
   if(total==last)return;
   var data=(Array)view.Invoke(buf,new object[]{(int)Math.Min(total-last,4096)});
   double now=(double)Stopwatch.GetTimestamp()/Stopwatch.Frequency;
   var line=new System.Text.StringBuilder();
   line.AppendFormat("{0:R} {1} {2} {3}",now,Prop(studio,"Rate"),total,data.Length);
   foreach(var s in data)line.AppendFormat(" {0} {1}",Field(s,"Ppg"),Field(s,"Ecg"));
   Console.WriteLine(line);
   last=total;
  };
  tick.Start();
  Console.WriteLine("READY");
  app.Run(win);
 }
}
